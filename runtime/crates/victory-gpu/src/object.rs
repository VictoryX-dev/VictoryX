//! What every console graphics object starts with: a function table
//! pointer, bookkeeping bits and a reference count. Tables begin with
//! IUnknown's three slots. Our objects are static and never destroyed.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub type HRESULT = i32;
pub const S_OK: HRESULT = 0;
pub(crate) const S_FALSE: HRESULT = 1;
pub(crate) const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub(crate) const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub(crate) const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub(crate) const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub(crate) const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// What D3D and DXGI return for a missing item (adapter, output, private
/// data).
pub(crate) const NOT_FOUND: HRESULT = 0x887A_0002_u32 as i32;
pub(crate) const MORE_DATA: HRESULT = 0x887A_0003_u32 as i32;

pub type Iid = [u8; 16];

/// An interface id from its text form's fields, in memory order.
pub const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Iid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [
        a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6],
        d[7],
    ]
}

pub fn guid_text(g: &Iid) -> String {
    let a = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let b = u16::from_le_bytes([g[4], g[5]]);
    let c = u16::from_le_bytes([g[6], g[7]]);
    let d: String = g[8..].iter().map(|x| format!("{x:02x}")).collect();
    format!("{a:08x}-{b:04x}-{c:04x}-{}-{}", &d[..4], &d[4..])
}

#[repr(C)]
pub struct Object {
    functions: *const *const (),
    /// Device index (bits 0-2) and bookkeeping bits; all zero.
    bits: u32,
    refs: AtomicU32,
}
// SAFETY: the table is static and immutable; the count is atomic.
unsafe impl Sync for Object {}

impl Object {
    pub(crate) const fn new<const N: usize>(table: &'static Table<N>) -> Self {
        Object {
            functions: table.0.as_ptr(),
            bits: 0,
            refs: AtomicU32::new(0),
        }
    }
}

pub(crate) type This = *const Object;

#[repr(transparent)]
pub(crate) struct Table<const N: usize>(pub [*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

/// The references held on `this` now.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn references(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    unsafe { &*this }.refs.load(Ordering::Acquire)
}

/// A reference more to `this`, only while it still has one: `false` when its
/// count already reached 0 (it is being freed). For a lookup that finds an
/// object under a table's lock and uses it after the lock is let go
/// ([`crate::resource::alias_of`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn add_ref_alive(this: This) -> bool {
    // SAFETY: `this` is one of our objects, not freed yet (the caller holds
    // the lock its table is changed under, and an object leaves the table
    // before it is freed).
    let refs = &unsafe { &*this }.refs;
    refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| (n > 0).then(|| n + 1)).is_ok()
}

pub(crate) extern "system" fn release(this: This) -> u32 {
    // SAFETY: `this` is one of our objects.
    let refs = &unsafe { &*this }.refs;
    let _ = refs.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
    refs.load(Ordering::Relaxed)
}

/// Answers an interface query (or any call handing out an object): a new
/// reference to `found`, or null and `E_NOINTERFACE`.
pub(crate) fn answer(kind: usize, iid: *const Iid, found: Option<This>, out: *mut This) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let hr = match found {
        Some(object) => {
            add_ref(object);
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(object) };
            return S_OK;
        }
        None => E_NOINTERFACE,
    };
    // SAFETY: the title passes an interface id (null is tolerated).
    let iid = unsafe { iid.as_ref() }.map(guid_text).unwrap_or_default();
    tracing::warn!(object = KINDS[kind], %iid, "unknown interface");
    // SAFETY: checked non-null.
    unsafe { out.write(std::ptr::null()) };
    hr
}

/// `IUnknown`, which every COM object answers for.
pub(crate) const IUNKNOWN: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// Whether `iid` is one of `known`, or `IUnknown`.
pub(crate) fn is(iid: *const Iid, known: &[Iid]) -> bool {
    // SAFETY: the title passes an interface id (null is tolerated).
    unsafe { iid.as_ref() }.is_some_and(|i| *i == IUNKNOWN || known.contains(i))
}

/// Hands a new object to the title as one of `known`, or drops it. `T`
/// starts with its `Object`; its table's release slot is
/// [`release_boxed::<T>`].
pub(crate) fn hand_out<T>(
    kind: usize,
    object: Box<T>,
    iid: *const Iid,
    known: &[Iid],
    out: *mut This,
) -> HRESULT {
    if !is(iid, known) {
        return answer(kind, iid, None, out);
    }
    if out.is_null() {
        // Asked only whether creation would succeed.
        return S_FALSE;
    }
    answer(kind, iid, Some(Box::into_raw(object).cast()), out)
}

/// Release for objects made by [`hand_out`]: the last reference frees it.
pub(crate) fn release_boxed<T>(this: This) -> u32 {
    release_with::<T>(this, None)
}

/// [`release_boxed`] for the kinds a list's commands name (resources,
/// pipelines, descriptor and query heaps, root and command signatures): with
/// thin lists (`VICTORY_THIN=1`) the stream names them by address until our
/// threads translate it, so the last reference frees the object only once
/// every recording counted before it is translated ([`deferred_free`]).
/// `at_release` runs then, at the release, only if the free waits: what of
/// the drop must not wait (a resource leaves what finds it by address), and
/// the host memory the object keeps while it waits, for the count.
pub(crate) fn release_recorded<T>(this: This, at_release: fn(This) -> u64) -> u32 {
    release_with::<T>(this, Some(at_release))
}

/// For [`release_recorded`]: kinds with nothing to do at the release and
/// no host memory worth counting.
pub(crate) fn no_bytes(_: This) -> u64 {
    0
}

fn release_with<T>(this: This, recorded: Option<fn(This) -> u64>) -> u32 {
    // SAFETY: `this` is the header of a boxed `T`.
    let refs = &unsafe { &*this }.refs;
    match refs.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) {
        Ok(1) => {
            let address = this as usize;
            #[cfg(windows)]
            {
                // Remove from authoritative `LIVE_RESOURCES` and invalidate
                // watching `CompactRecording`s (SeqCst) strictly BEFORE
                // checking `rematerialize_barrier_active()` / `untranslated()`.
                // Any concurrent `build()` / `rematerialize()` holding a
                // `RematerializeBarrier` that observes `is_live_resource == true`
                // or `invalidated == false` is guaranteed to force `deferred_free`
                // below, closing every lookup-to-dereference UAF window (F-04, N-01, R3-3).
                // Zero locks when `VICTORY_PREBUILD_V2=0` (`OnceLock::get()` is `None`).
                crate::resource::live_resources_remove(address);
                crate::list::thin::on_guest_object_released(address);
            }
            let keys = (address, [u8::MIN; 16])..=(address, [u8::MAX; 16]);
            {
                let mut data = private_data();
                // An object's IDs are contiguous in key order. Seek directly to
                // them so releases don't visit private data held by other objects.
                while let Some((&key, _)) = data.range(keys.clone()).next() {
                    data.remove(&key);
                }
            }
            #[cfg(windows)]
            // (`VICTORY_RETIRE_BY_OWNER=0`: freed at once as RC2 unless an active
            // `RematerializeBarrier` requires deferred retirement regardless of
            // `VICTORY_AB` transitions, R3-3.)
            if let Some(at_release) = recorded
                && (crate::host::retire_by_owner()
                    || crate::list::thin::rematerialize_barrier_active())
                && let Some(newest) = crate::list::thin::untranslated()
            {
                // (Timed: what the release itself does under the owner
                // rule, which no go's time holds. Only a release that
                // waits comes here.)
                let began = std::time::Instant::now();
                let bytes = at_release(this);
                note_release_work(began.elapsed().as_micros() as u64);
                deferred_free(newest, address, bytes, drop_boxed::<T>);
                return 0;
            }
            #[cfg(not(windows))]
            let _ = recorded;
            drop_boxed::<T>(address);
            0
        }
        Ok(n) => n - 1,
        Err(_) => 0,
    }
}

/// Frees a boxed `T` whose last reference went.
fn drop_boxed<T>(address: usize) {
    // SAFETY: that was the last reference to a `Box<T>`.
    drop(unsafe { Box::from_raw(address as *mut T) });
}

/// An object whose last reference went while a thin recording counted
/// before was not translated yet (retirement by ownership, F5).
#[cfg(windows)]
struct Waiting {
    /// The newest recording counted then ([`crate::list::thin::untranslated`]).
    newest: u64,
    address: usize,
    /// Its host bytes, for the count.
    bytes: u64,
    /// When it was released ([`crate::host::now_us`]).
    at: u64,
    free: fn(usize),
}

/// The objects waiting so: freed, whole, once every recording up to their
/// number is translated or let go of ([`translated_through`]). Until then
/// the object and its host copy are as before the release, for the stream
/// that names it to read; what finds it by address it has left already
/// ([`release_recorded`]'s `at_release`), and lookups that take a reference
/// (`add_ref_alive`) refuse it, its count being 0.
#[cfg(windows)]
static DEFERRED: Mutex<Vec<Waiting>> = Mutex::new(Vec::new());
/// The host bytes of [`DEFERRED`] (host copies of textures and their twins).
#[cfg(windows)]
static DEFERRED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Releases deferred so ([`DEFERRED`]) since the last line of thin lists,
/// and since the start; and the most waiting at once since the last line.
#[cfg(windows)]
pub(crate) static DEFERRALS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// What the releases that waited did themselves at the release
/// ([`release_recorded`]'s `at_release`: a resource leaves what finds it by
/// address), since the last line of thin lists: how many, their
/// microseconds and the longest one's. The goes' time ([`LET_GO`]) holds
/// none of it.
#[cfg(windows)]
pub(crate) static RELEASE_WORK: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start, for a whole session's sums and for the phases of
/// `VICTORY_AB` (`crate::ab`): the goes that freed something, the objects
/// they freed, their microseconds (a go inside another's frees left out,
/// as in [`LET_GO`]) and the longest go's; then the releases that waited:
/// how many, the microseconds of their own work and the longest one's
/// ([`RELEASE_WORK`]).
#[cfg(windows)]
pub(crate) static RETIRED_EVER: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// A release that waits did its own work in `us` ([`RELEASE_WORK`]).
#[cfg(windows)]
fn note_release_work(us: u64) {
    RELEASE_WORK[0].fetch_add(1, Ordering::Relaxed);
    RELEASE_WORK[1].fetch_add(us, Ordering::Relaxed);
    RELEASE_WORK[2].fetch_max(us, Ordering::Relaxed);
    RETIRED_EVER[4].fetch_add(1, Ordering::Relaxed);
    RETIRED_EVER[5].fetch_add(us, Ordering::Relaxed);
    RETIRED_EVER[6].fetch_max(us, Ordering::Relaxed);
}

/// A wait past which the oldest object waiting is said in the log, once.
#[cfg(windows)]
const LONG_WAIT_MS: u64 = 2000;

#[cfg(windows)]
fn deferred_free(newest: u64, address: usize, bytes: u64, free: fn(usize)) {
    let at = crate::host::now_us();
    let (waiting, oldest) = {
        let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        deferred.push(Waiting { newest, address, bytes, at, free });
        DEFERRED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        (deferred.len() as u64, deferred.first().map_or(at, |w| w.at))
    };
    DEFERRALS[0].fetch_add(1, Ordering::Relaxed);
    DEFERRALS[1].fetch_add(1, Ordering::Relaxed);
    DEFERRALS[2].fetch_max(waiting, Ordering::Relaxed);
    long_wait(at.saturating_sub(oldest) / 1000);
    // The recordings may have been translated between the look and the
    // push: their last one then found nothing to free.
    translated_through(crate::list::thin::oldest_untranslated());
}

/// Says once in the log that an object has waited `ms` for a recording to
/// be translated, if that is past [`LONG_WAIT_MS`]: which recording holds
/// it, how long it has been counted and how many words it handed over.
#[cfg(windows)]
fn long_wait(ms: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if ms < LONG_WAIT_MS || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    let (recording_ms, words) = crate::list::thin::oldest_holder();
    tracing::warn!(
        waited_ms = ms,
        waiting = deferred_now(),
        mb = deferred_bytes() >> 20,
        recording_ms,
        words,
        "an object the title released has waited past 2 s for a thin list recorded before its release to be translated: a list the title keeps open with calls in it holds every release after it (VICTORY_THIN; said once)"
    );
}

/// For the thin lists' line: [`long_wait`] of the oldest object waiting.
#[cfg(windows)]
pub(crate) fn look_at_waits() {
    let oldest = DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).first().map(|w| w.at);
    if let Some(at) = oldest {
        long_wait(crate::host::now_us().saturating_sub(at) / 1000);
    }
}

/// Tests: whether the object at `address` waits for its free.
#[cfg(all(test, windows))]
pub(crate) fn is_waiting(address: usize) -> bool {
    DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|w| w.address == address)
}

/// Frees the objects of [`DEFERRED`] that waited for recordings numbered
/// below `oldest`, the oldest recording not translated yet (`u64::MAX`:
/// none). Called as recordings are translated or let go of.
#[cfg(windows)]
pub(crate) fn translated_through(oldest: u64) {
    let due: Vec<Waiting> = {
        let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        if deferred.is_empty() {
            return;
        }
        let (due, wait): (Vec<_>, Vec<_>) = deferred.drain(..).partition(|w| w.newest < oldest);
        *deferred = wait;
        DEFERRED_BYTES.fetch_sub(due.iter().map(|w| w.bytes).sum::<u64>(), Ordering::Relaxed);
        due
    };
    if due.is_empty() {
        return;
    }
    // (Out of the lock: a freed object may release others.)
    let began = std::time::Instant::now();
    let n = due.len() as u64;
    // (A freed object may release others, whose own go is counted too.)
    let outer = IN_GO.replace(true);
    for w in due {
        (w.free)(w.address);
    }
    IN_GO.set(outer);
    let us = began.elapsed().as_micros() as u64;
    note_go(&LET_GO, n, us, crate::list::thin::translating_here(), outer);
    // (And since the start, which the line does not take: [`RETIRED_EVER`].)
    RETIRED_EVER[0].fetch_add(1, Ordering::Relaxed);
    RETIRED_EVER[1].fetch_add(n, Ordering::Relaxed);
    RETIRED_EVER[2].fetch_add(if outer { 0 } else { us }, Ordering::Relaxed);
    RETIRED_EVER[3].fetch_max(us, Ordering::Relaxed);
}

/// Whether a resource whose last release waits leaves its tables once
/// (on; `VICTORY_RELEASE_LEAVE_ONCE=0`: twice, as before the sitting of
/// 2026-12-02, whose session 5 had the longest burst of deferred releases
/// at 1.5 ms where session 2, without it, had 19.2; `VICTORY_AB` may turn
/// it, diagnostics builds). A waiting resource leaves what finds it by
/// address at its release, and its drop, in the go, did all of it again:
/// for a buffer a second take of the buffers' table's write lock, each of
/// which makes every thread that remembered a buffer look it up again, in
/// bursts of hundreds as a recording is translated. On: the drop leaves out
/// the two tables entered only when a resource is made (the textures', the
/// buffers'), and the line of submissions is woken before the go, not
/// after it. Safe to turn at any moment: the release marks the resource
/// when it is on, the drop goes by the mark alone, and the order of the
/// wake and the go changes nothing either reads.
#[cfg(windows)]
pub(crate) fn leave_once() -> bool {
    crate::toggled!("VICTORY_RELEASE_LEAVE_ONCE")
}

/// Since the start: waited resources whose drop left out the tables they
/// had left at their release ([`leave_once`]).
pub(crate) static LEFT_ONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
thread_local! {
    /// This thread is in a go ([`translated_through`]'s frees).
    static IN_GO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is freeing waiting objects now (for the count of
/// the buffers' table's changes that come from a go, `crate::shadow`).
#[cfg(windows)]
pub(crate) fn in_go() -> bool {
    IN_GO.get()
}

/// Counts a go of `n` objects that took `us` in `counts` ([`LET_GO`]);
/// `translating`: on a thread that translates lists; `nested`: begun by a
/// free of another go on this thread, whose time already holds this one's
/// (it is counted as a go, with its objects and for the longest, and its
/// time is left out of the sums).
#[cfg(windows)]
fn note_go(counts: &[std::sync::atomic::AtomicU64; 8], n: u64, us: u64, translating: bool, nested: bool) {
    // (A go inside another's frees: the outer one's time holds its own.)
    let sum = if nested { 0 } else { us };
    counts[0].fetch_add(1, Ordering::Relaxed);
    counts[1].fetch_add(n, Ordering::Relaxed);
    counts[2].fetch_max(n, Ordering::Relaxed);
    counts[3].fetch_add(sum, Ordering::Relaxed);
    counts[4].fetch_max(us, Ordering::Relaxed);
    if !translating {
        counts[5].fetch_add(1, Ordering::Relaxed);
        counts[6].fetch_add(sum, Ordering::Relaxed);
        counts[7].fetch_max(us, Ordering::Relaxed);
    }
}

/// The goes of [`translated_through`] that freed something, since the last
/// line of thin lists: how many, the objects they freed, the most in one
/// go, the microseconds they took and the longest go; and of them those on
/// a thread that is not one of the translating threads (`victory-list-*`):
/// how many, their microseconds and the longest. Such a thread is whatever
/// else lets a recording go or releases an object: by the code a title's
/// thread (its reset or release of a list whose recording was not
/// translated to its end, or its release of an object as the last
/// recording before it was just translated), but the count does not tell a
/// title's thread from another of ours. A go frees
/// each object whole (`Drop`): for a resource its tables' locks, its
/// committed title memory and the retirement of its host copy.
#[cfg(windows)]
pub(crate) static LET_GO: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Objects of [`DEFERRED`] waiting now.
#[cfg(windows)]
pub(crate) fn deferred_now() -> usize {
    DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The host bytes of the objects of [`DEFERRED`] waiting now.
#[cfg(windows)]
pub(crate) fn deferred_bytes() -> u64 {
    DEFERRED_BYTES.load(Ordering::Relaxed)
}

/// Private data of every object, by object address and id.
static PRIVATE: Mutex<BTreeMap<(usize, Iid), Vec<u8>>> = Mutex::new(BTreeMap::new());

fn private_data() -> std::sync::MutexGuard<'static, BTreeMap<(usize, Iid), Vec<u8>>> {
    PRIVATE.lock().unwrap_or_else(|e| e.into_inner())
}

extern "system" fn get_private_data(
    this: This,
    id: *const Iid,
    size: *mut u32,
    data: *mut u8,
) -> HRESULT {
    // SAFETY: the title passes an id and its buffer size (null is tolerated).
    let (Some(id), Some(size)) = (unsafe { (id.as_ref(), size.as_mut()) }) else {
        return E_INVALIDARG;
    };
    let map = private_data();
    let Some(value) = map.get(&(this as usize, *id)) else {
        *size = 0;
        return NOT_FOUND;
    };
    let len = value.len() as u32;
    let room = std::mem::replace(size, len);
    if data.is_null() {
        return S_OK;
    }
    if room < len {
        return MORE_DATA;
    }
    // SAFETY: the buffer holds `room` >= `len` bytes.
    unsafe { data.copy_from_nonoverlapping(value.as_ptr(), value.len()) };
    S_OK
}

/// Null data removes the entry.
extern "system" fn set_private_data(
    this: This,
    id: *const Iid,
    size: u32,
    data: *const u8,
) -> HRESULT {
    // SAFETY: the title passes an id (null is tolerated).
    let Some(&id) = (unsafe { id.as_ref() }) else {
        return E_INVALIDARG;
    };
    let mut map = private_data();
    if data.is_null() {
        map.remove(&(this as usize, id));
    } else {
        // SAFETY: the title passes `size` bytes.
        let value = unsafe { std::slice::from_raw_parts(data, size as usize) };
        map.insert((this as usize, id), value.to_vec());
    }
    S_OK
}

/// Fills a D3D12 table's object methods: private data and name (setting
/// an interface as private data stays unwritten).
pub(crate) const fn d3d12_object<const N: usize>(mut f: [*const (); N]) -> [*const (); N] {
    f[3] = get_private_data as *const (); // 0x18
    f[4] = set_private_data as *const (); // 0x20
    f[6] = set_name as *const (); // 0x30
    f
}

/// The object methods' name setter: names only reach our log.
pub(crate) extern "system" fn set_name(this: This, name: *const u16) -> HRESULT {
    let name = if name.is_null() {
        String::new()
    } else {
        // SAFETY: a non-null name is NUL-terminated UTF-16.
        let len = (0..).take_while(|&i| unsafe { *name.add(i) } != 0).count();
        // SAFETY: `len` units were just read.
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, len) })
    };
    tracing::debug!(object = ?this, %name, "named");
    S_OK
}

/// The device-child method: the device that made the object, as any of
/// the interfaces the device itself answers to.
pub(crate) extern "system" fn parent_device(_: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let device = crate::device::device();
    answer(
        DEVICE,
        iid,
        crate::device::is_device(iid).then_some(device),
        out,
    )
}

pub(crate) const DEVICE: usize = 0;
pub(crate) const DXGI_DEVICE: usize = 1;
pub(crate) const ADAPTER: usize = 2;
pub(crate) const FACTORY: usize = 3;
pub(crate) const OUTPUT: usize = 4;
pub(crate) const HEAP: usize = 5;
pub(crate) const RESOURCE: usize = 6;
pub(crate) const FENCE: usize = 7;
pub(crate) const QUEUE: usize = 8;
pub(crate) const ALLOCATOR: usize = 9;
pub(crate) const LIST: usize = 10;
pub(crate) const DESCRIPTOR_HEAP: usize = 11;
pub(crate) const ROOT_SIGNATURE: usize = 12;
pub(crate) const QUERY_HEAP: usize = 13;
pub(crate) const COMMAND_SIGNATURE: usize = 14;
pub(crate) const PIPELINE: usize = 15;
const KINDS: [&str; 16] = [
    "device",
    "DXGI device",
    "adapter",
    "factory",
    "output",
    "heap",
    "resource",
    "fence",
    "command queue",
    "command allocator",
    "command list",
    "descriptor heap",
    "root signature",
    "query heap",
    "command signature",
    "pipeline state",
];

const MAX_SLOTS: usize = 160;

/// Which unwritten slots have been reported; each is logged once.
static REPORTED: [[AtomicBool; MAX_SLOTS]; KINDS.len()] =
    [const { [const { AtomicBool::new(false) }; MAX_SLOTS] }; KINDS.len()];

/// Logged once per slot, with the caller's offset in its module (the title
/// image for title calls). Wrong for a slot that returns a value instead of
/// an `HRESULT`.
extern "system" fn missing<const KIND: usize, const SLOT: usize>() -> HRESULT {
    if !REPORTED[KIND][SLOT].swap(true, Ordering::Relaxed) {
        tracing::warn!(
            object = KINDS[KIND],
            slot = format_args!("{:#x}", SLOT * 8),
            caller = caller(),
            "method not implemented"
        );
    }
    E_NOTIMPL
}

/// The return address of whoever called our caller, as `+offset` into its
/// module.
#[inline(never)]
fn caller() -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleHandleExW,
        };
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame; skips this function and its caller.
        if unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1 {
            let mut module = std::ptr::null_mut();
            // SAFETY: looks up the module holding the address, no reference.
            let found = unsafe {
                GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                        | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    frame as *const u16,
                    &mut module,
                )
            };
            if found != 0 {
                return format!("+{:#x}", frame as usize - module as usize);
            }
            return format!("{frame:?}");
        }
    }
    String::new()
}

/// Accepts and ignores (debug-only settings).
pub(crate) extern "system" fn ignore() -> HRESULT {
    S_OK
}

macro_rules! missing {
    ($kind:ident; $($slot:literal)*) => { [$(missing::<$kind, $slot> as *const ()),*] };
}

/// A table of `N` slots that log and fail; callers fill in what they have.
/// Tables are made longer than the interfaces we know, so that a method a
/// newer title adds logs instead of jumping into whatever follows the table.
pub(crate) const fn missing_table<const KIND: usize, const N: usize>() -> [*const (); N] {
    let all = missing!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    assert!(N <= all.len());
    let mut table = [std::ptr::null(); N];
    let mut i = 0;
    while i < N {
        table[i] = all[i];
        i += 1;
    }
    table[1] = add_ref as *const ();
    table[2] = release as *const ();
    table
}

#[cfg(test)]
pub(crate) fn slot<F: Copy>(object: This, offset: usize) -> F {
    // SAFETY: `object` is ours and its table has the slot.
    let f = unsafe { *(*object).functions.add(offset / 8) };
    // SAFETY: the caller names the slot's signature.
    unsafe { std::mem::transmute_copy(&f) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAG: Iid = [1; 16];
    const OTHER_TAG: Iid = [2; 16];

    extern "system" fn release_test_object(this: This) -> u32 {
        release_boxed::<Object>(this)
    }

    fn new_test_object() -> This {
        static TABLE: Table<7> = {
            let mut functions = d3d12_object(missing_table::<DEVICE, 7>());
            functions[2] = release_test_object as *const ();
            Table(functions)
        };
        let mut this = std::ptr::null();
        assert_eq!(
            hand_out(
                DEVICE,
                Box::new(Object::new(&TABLE)),
                &TAG,
                &[TAG],
                &mut this
            ),
            S_OK
        );
        this
    }

    /// A reference is added only while the object still has one.
    #[test]
    fn a_reference_is_added_only_to_a_live_object() {
        static TABLE: Table<7> = Table(d3d12_object(missing_table::<DEVICE, 7>()));
        // (Not boxed: `release` here only counts.)
        let object = Object::new(&TABLE);
        let this: This = &object;
        assert!(!add_ref_alive(this), "none yet");
        assert_eq!(add_ref(this), 1);
        assert!(add_ref_alive(this));
        assert_eq!(release(this), 1);
        assert_eq!(release(this), 0);
        assert!(!add_ref_alive(this), "being freed: not taken again");
        assert_eq!(object.refs.load(Ordering::Relaxed), 0);
    }

    /// The goes that free waiting objects are counted: how many, their
    /// objects, the most in one go, their time and the longest, and apart
    /// those on a thread that does not translate lists.
    #[cfg(windows)]
    #[test]
    fn goes_are_counted_with_their_largest_and_longest() {
        let counts = [const { std::sync::atomic::AtomicU64::new(0) }; 8];
        note_go(&counts, 3, 40, true, false);
        note_go(&counts, 424, 9_000, false, false);
        note_go(&counts, 1, 10, false, false);
        let got = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
        assert_eq!(got, [3, 428, 424, 9_050, 9_000, 2, 9_010, 9_000]);
        // A go inside another's frees: counted, with its objects and for
        // the longest, but its time is in the outer one's already.
        note_go(&counts, 500, 9_500, false, true);
        let got = counts.each_ref().map(|c| c.load(Ordering::Relaxed));
        assert_eq!(got, [4, 928, 500, 9_050, 9_500, 3, 9_010, 9_500]);
    }

    #[test]
    fn private_data_is_scoped_to_object_and_id() {
        let first = new_test_object();
        let second = new_test_object();
        let set =
            slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(first, 0x20);
        let get =
            slot::<extern "system" fn(This, *const Iid, *mut u32, *mut u8) -> HRESULT>(first, 0x18);
        let release = slot::<extern "system" fn(This) -> u32>(first, 0x10);

        assert_eq!(set(first, &TAG, 1, b"a".as_ptr()), S_OK);
        assert_eq!(set(first, &OTHER_TAG, 0, b"".as_ptr()), S_OK);
        assert_eq!(set(second, &TAG, 2, b"bc".as_ptr()), S_OK);
        assert_eq!(set(first, &TAG, 3, b"def".as_ptr()), S_OK);
        assert_eq!(add_ref(first), 2);
        assert_eq!(release(first), 1);

        let mut size = 0;
        let mut data = [0; 3];
        assert_eq!(get(first, &TAG, &mut size, std::ptr::null_mut()), S_OK);
        assert_eq!(size, 3);
        size = 1;
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), MORE_DATA);
        assert_eq!(size, 3);
        assert_eq!(data, [0; 3]);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data, b"def");

        assert_eq!(set(first, &TAG, 99, std::ptr::null()), S_OK);
        assert_eq!(get(first, &TAG, &mut size, data.as_mut_ptr()), NOT_FOUND);
        assert_eq!(size, 0);
        assert_eq!(get(first, &OTHER_TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(size, 0);
        assert_eq!(release(first), 0);
        size = 3;
        assert_eq!(get(second, &TAG, &mut size, data.as_mut_ptr()), S_OK);
        assert_eq!(&data[..size as usize], b"bc");
        assert_eq!(release(second), 0);
    }

    #[test]
    #[ignore = "synthetic release benchmark; run with --release --ignored --nocapture"]
    fn benchmark_private_data_release() {
        use std::hint::black_box;
        use std::time::Instant;

        const RELEASES: usize = 50_000;
        for count in [128, 512, 1024] {
            let live: Vec<_> = (0..count).map(|_| new_test_object()).collect();
            let set = slot::<extern "system" fn(This, *const Iid, u32, *const u8) -> HRESULT>(
                live[0], 0x20,
            );
            let release = slot::<extern "system" fn(This) -> u32>(live[0], 0x10);
            for &object in &live {
                assert_eq!(set(object, &TAG, 1, b"a".as_ptr()), S_OK);
            }
            let mut samples = [0.0; 5];
            for sample in &mut samples {
                let mut retiring: Vec<_> = (0..256).map(|_| new_test_object()).collect();
                let retiring_count = retiring.len();
                let start = Instant::now();
                for index in 0..RELEASES {
                    let object = new_test_object();
                    if index % 4 == 0 {
                        assert_eq!(set(object, &TAG, 1, b"b".as_ptr()), S_OK);
                    }
                    let old = std::mem::replace(&mut retiring[index % retiring_count], object);
                    black_box(release(black_box(old)));
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / RELEASES as f64;
                for object in retiring {
                    assert_eq!(release(object), 0);
                }
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "{count:4} live entries: {:8.1} ns/object (median)",
                samples[2]
            );
            for object in live {
                assert_eq!(release(object), 0);
            }
        }
    }

    #[test]
    fn final_release_clears_private_data_before_drop() {
        #[repr(C)]
        struct OwnedObject(Object);

        impl Drop for OwnedObject {
            fn drop(&mut self) {
                let address = std::ptr::from_ref(&self.0) as usize;
                let data = private_data();
                assert!(!data.contains_key(&(address, [u8::MIN; 16])));
                assert!(!data.contains_key(&(address, TAG)));
                assert!(!data.contains_key(&(address, [u8::MAX; 16])));
            }
        }

        static TABLE: Table<0> = Table([]);
        let this: This = Box::into_raw(Box::new(OwnedObject(Object::new(&TABLE)))).cast();
        assert_eq!(add_ref(this), 1);
        for id in [[u8::MIN; 16], TAG, [u8::MAX; 16]] {
            assert_eq!(set_private_data(this, &id, 1, b"a".as_ptr()), S_OK);
        }
        assert_eq!(release_boxed::<OwnedObject>(this), 0);
    }

    #[test]
    fn guids_round_trip_through_text() {
        let g = guid(
            0x189819f1,
            0x1db6,
            0x4b57,
            [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
        );
        assert_eq!(g[..4], [0xf1, 0x19, 0x98, 0x18]);
        assert_eq!(guid_text(&g), "189819f1-1db6-4b57-be54-1821339b85f7");
    }

    /// Every COM object answers for `IUnknown`, and with one pointer
    /// whichever of its interfaces is asked: the object's identity.
    #[test]
    fn every_object_answers_for_iunknown() {
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        let unknown = |object: This| {
            let mut found = std::ptr::null();
            let hr = slot::<Query>(object, 0)(object, &IUNKNOWN, &mut found);
            (hr, found)
        };
        let device = crate::device::device();
        let mut fence = std::ptr::null();
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, fence_iid, &mut fence),
            S_OK
        );
        assert_eq!(unknown(device), (S_OK, device));
        assert_eq!(unknown(fence), (S_OK, fence));
        // The DXGI device is the same object as the device it answers for.
        assert_eq!(unknown(crate::dxgi::device()), (S_OK, device));
        // An id nobody has is still nobody's.
        let mut found = fence;
        let nobodys = guid(0x189819f1, 0x1db6, 0x4b57, [0xbe; 8]);
        assert_eq!(
            slot::<Query>(fence, 0)(fence, &nobodys, &mut found),
            E_NOINTERFACE
        );
        assert!(found.is_null());
        slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence);
    }
}
