//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers),
    /// and when each was asked for (`crate::spikes::now`), for the spike line.
    waiters: Mutex<Vec<(u64, usize, Option<std::time::Instant>)>>,
    /// Strictly monotonic provenance identity under `VICTORY_PREBUILD_V2=1`
    /// (`0` when disabled so `Drop` takes zero locks, R4-2).
    #[cfg(windows)]
    v2_id: u64,
    #[cfg(all(test, windows))]
    drop_probe: DropProbe,
}

#[cfg(all(test, windows))]
#[derive(Default)]
struct DropProbe(Option<Box<dyn FnOnce() + Send>>);

#[cfg(all(test, windows))]
impl Drop for DropProbe {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

#[cfg(windows)]
static NEXT_FENCE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(windows)]
impl Drop for Fence {
    fn drop(&mut self) {
        // Clean up provenance strictly BEFORE Box deallocation so the allocator
        // cannot recycle this object's address while cleanup is pending, and
        // delayed queued operations carrying `self.v2_id` cannot republish
        // metadata (R4-2). Zero locks when `VICTORY_PREBUILD_V2=0` (`v2_id == 0`).
        if self.v2_id != 0 {
            crate::prebuild_v2::on_fence_released(self.v2_id);
        }
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

/// Returns the strictly monotonic provenance ID of live fence `this`
/// (`0` when `this` is null or `VICTORY_PREBUILD_V2=0` with zero locks, R4-2).
#[cfg(windows)]
pub(crate) fn fence_id(this: This) -> u64 {
    if this.is_null() || !crate::prebuild_v2::on() {
        return 0;
    }
    fence(this).v2_id
}

#[cfg(all(test, windows))]
pub(crate) fn test_fence_id(this: This) -> u64 {
    fence_id(this)
}

#[cfg(all(test, windows))]
pub(crate) fn test_set_drop_probe(this: This, f: impl FnOnce() + Send + 'static) {
    // SAFETY: test holds exclusive access to live `Fence` prior to final `Release()`.
    unsafe { (*this.cast_mut().cast::<Fence>()).drop_probe = DropProbe(Some(Box::new(f))) };
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // Validate requested interface and output pointer BEFORE allocating
    // `v2_id`, registering provenance, or constructing `Box<Fence>` (R4-2).
    if !object::is(iid, &FENCE_IIDS) {
        return object::answer(FENCE, iid, None, out);
    }
    if out.is_null() {
        return object::S_FALSE;
    }
    tracing::debug!(initial, flags, "fence");
    #[cfg(windows)]
    let v2_id = if crate::prebuild_v2::on() {
        let id = NEXT_FENCE_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id != 0, "fence v2_id overflowed u64");
        crate::prebuild_v2::on_fence_created(id, initial);
        id
    } else {
        0
    };
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        #[cfg(windows)]
        v2_id,
        #[cfg(all(test, windows))]
        drop_probe: DropProbe::default(),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        #[cfg(windows)]
        if crate::host::late() {
            drop(waiters);
            crate::queue::before_sync();
            // VICTORY_FENCE_UNLOCKED=1 with the relay: no settle first. The
            // relay's thread lands flights in order and sets this value
            // (`Late::Signal`) without the submission lock; the settle holds
            // that lock until the whole line is empty, so the submitting
            // thread stands behind a title thread waiting for its own value.
            if crate::host::relay() && fence_unlocked() {
                if wait_unlocked(fence, value) {
                    unlocked_count(0);
                    return S_OK;
                }
                // Not reached unlocked: the settle once, as without it.
                unlocked_count(1);
            }
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            tracing::warn!(value, "blocking fence wait not implemented");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        tracing::warn!(value, "blocking fence wait not implemented");
        return E_NOTIMPL;
    }
    waiters.push((value, event as usize, crate::spikes::now()));
    S_OK
}
/// `VICTORY_FENCE_UNLOCKED=1` (off by default; only with the relay,
/// `VICTORY_RELAY`): a blocking fence wait (`SetEventOnCompletion` with no
/// event) waits up to 250 ms for the value the relay's thread sets, without
/// settling everything in the air under the submission lock first; not
/// reached by then, it settles as before. From SeggsHaver/VictorEZ 3aa76c9.
#[cfg(windows)]
fn fence_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FENCE_UNLOCKED").is_some_and(|v| v == "1");
        if on {
            tracing::info!(relay = crate::host::relay(), "VICTORY_FENCE_UNLOCKED=1: blocking fence waits do not settle under the submission lock");
        }
        on
    })
}

/// [`fence_unlocked`]'s wait: whether `fence` reached `value` within 250 ms
/// ([`set`] wakes it).
#[cfg(windows)]
fn wait_unlocked(fence: &Fence, value: u64) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
    loop {
        let current = fence.value.load(Ordering::Acquire);
        if current >= value {
            return true;
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return false;
        }
        let ms = (deadline - now).as_millis().min(10) as u32;
        // SAFETY: waits on the fence's own u64 until it changes, a wake by
        // `set` or the timeout.
        unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                (&raw const fence.value).cast(),
                (&raw const current).cast(),
                size_of::<u64>(),
                ms.max(1),
            );
        }
        crate::queue::release_held(false);
    }
}

/// Blocking fence waits with [`fence_unlocked`]: `[met without a settle,
/// fell back to a settle]`; logged every 5 s or so while there are any.
#[cfg(windows)]
fn unlocked_count(which: usize) {
    use std::sync::atomic::AtomicU64;
    static COUNTS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    COUNTS[which].fetch_add(1, Ordering::Relaxed);
    let now = crate::host::coarse_ms();
    let last = LOGGED.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 5_000 && LOGGED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        tracing::info!(
            met = COUNTS[0].swap(0, Ordering::Relaxed),
            fell_back = COUNTS[1].swap(0, Ordering::Relaxed),
            "blocking fence waits without a settle in the last 5 seconds (VICTORY_FENCE_UNLOCKED)"
        );
    }
}

/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event, asked)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
            crate::spikes::since(crate::spikes::k::FENCE_EVENT, asked, || (this as u64, wanted));
        }
        !reached
    });    drop(waiters);
    // A blocking wait of `VICTORY_FENCE_UNLOCKED` waits on the value.
    #[cfg(windows)]
    if fence_unlocked() {
        // SAFETY: wakes the threads waiting on the fence's value, if any.
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.value).cast()) };
    }
}
/// Signals `this` on behalf of a command queue (`queue::signal` fallback)
/// without recording a CPU `ID3D12Fence::Signal` origin (R3-2).
pub(crate) fn signal_from_queue(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    #[cfg(windows)]
    if crate::prebuild_v2::on() {
        crate::prebuild_v2::note_cpu_fence_signal(fence(this).v2_id, value);
    }
    signal_from_queue(this, value)
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
