use super::Batch;
use crate::shadow::Shadow;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
    VirtualAlloc,
};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// Title memory for the tests (never given back: copies of it stay in
/// the guards): write-watched, or a view of a section.
fn title(len: usize, view: bool) -> usize {
    // SAFETY: plain allocations.
    let at = unsafe {
        if view {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            // As the runtime tells of it.
            crate::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::title_memory_view(at, len, section as usize, 0);
            at
        } else {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
        }
    };
    assert_ne!(at, 0);
    at
}

/// Title memory of `blocks` pages in a placeholder, one view to a page,
/// and every fourth page not there: as a title that streams has it.
fn with_holes(blocks: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
        VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a placeholder and a section of our own.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            blocks * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(at, 0);
        let len = blocks * PAGE;
        let section =
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
        for block in (0..blocks).filter(|b| b % 4 != 3) {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            crate::title_memory_remapped(to, PAGE);
        }
        at
    }
}

fn memory(len: usize) -> *mut u8 {
    // SAFETY: a plain allocation.
    unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// Prepares as a submission does: one asking for all the ranges, the
/// refreshes in several flushes, the asking's end.
fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
    // One at a time, as submissions are.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
    crate::watch::ask_once(&asked);
    let mut batch = Batch::default();
    for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
        for (shadow, at, len) in part {
            batch.add(shadow, *at, *len);
        }
        batch.flush();
    }
    crate::watch::ask_once_end();
}

/// Whatever is written where, by the title or by us, and whichever
/// copies (of both kinds of memory, over one another, none on a page
/// line) are refreshed in which ranges: a refreshed range holds what
/// title memory holds.
#[test]
fn refreshed_ranges_hold_title_memory() {
    // SAFETY (all blocks): title memory and copies of the test's own,
    // written by this thread and, in `Batch::flush`, by the threads that
    // refresh, which are done when it returns.
    let mut random = Random(0x1234_5678_9ABC_DEF1);
    const LEN: usize = 24 * PAGE;
    let regions = [title(LEN, false), title(LEN, true)];
    let mut copies = Vec::new();
    for &region in &regions {
        for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
            let data = memory(to - from);
            copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
        }
    }
    let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
    for round in 0..600 {
        for _ in 0..random.below(4) {
            let at = regions[random.below(2)] + random.below(LEN - 64);
            let n = 1 + random.below(60);
            if random.below(3) == 0 {
                // What shaders wrote.
                let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                Shadow::put(at, &was, &now);
                assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                continue;
            }
            for i in 0..n {
                unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
            }
        }
        let mut ranges = Vec::new();
        for (shadow, _) in &copies {
            if random.below(3) == 0 {
                continue;
            }
            let (start, len) = shadow.span();
            let (start, len) = (start as usize, len as usize);
            // Often the range of the time before, as a list's is.
            let from = if random.below(2) == 0 { 0 } else { random.below(len) };
            let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
            ranges.push((shadow.clone(), start + from, n));
        }
        if ranges.is_empty() {
            continue;
        }
        let flushes = 1 + random.below(3);
        submission(&ranges, flushes);
        for (shadow, at, n) in &ranges {
            let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
            let start = shadow.span().0 as usize;
            let same = unsafe {
                std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
            };
            assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
        }
    }
}

/// A copy in the card's memory, with the card's side and the sends to it
/// played by the test.
struct Carded {
    shadow: Arc<Shadow>,
    data: usize,
    start: usize,
    len: usize,
    /// The last send, the last send every fetch to come is behind, and
    /// the card's bytes: the queue's order is the order it is locked in.
    card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
    /// Whether a flight that writes it has not landed.
    flying: std::sync::atomic::AtomicBool,
    /// The dword of each eight its shaders write.
    class: usize,
}

impl Carded {
    fn new(start: usize, len: usize, class: usize) -> Carded {
        let data = memory(len);
        Carded {
            shadow: Shadow::unbacked(start as u64, data, len as u64, true),
            data: data as usize,
            start,
            len,
            card: std::sync::Mutex::new((0, 0, vec![0; len])),
            flying: std::sync::atomic::AtomicBool::new(false),
            class,
        }
    }

    /// What changed on the CPU's side goes up.
    fn send(&self) {
        let mut card = self.card.lock().unwrap();
        card.0 += 1;
        let (number, merged) = (card.0, card.1);
        for (a, b) in self.shadow.send_up(number, merged) {
            // SAFETY: the copy's bytes; nothing writes those that are to
            // go up.
            unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
        }
    }
}

/// Everything at once: the title writes its memory on two threads, the
/// submitting thread puts its bytes in under shader writes
/// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
/// the card's memory, one not), sends up what changed and declares what
/// the next flight's shaders write, and what flights wrote is landed
/// meanwhile (`crate::land`, beside the guards). When all of it stands
/// still and the copies are refreshed once more, each of them, and the
/// card's side of those that have one, hold what title memory holds, and
/// title memory what was written last.
///
/// Into the first copy shaders write besides through a view nobody
/// declared, words the title does not write: nothing that goes up ever
/// puts an older value over those.
///
/// (It fails in the first rounds if `landed_beside` notes nothing, or
/// only takes the block out of the guards' clean ones and leaves its bit,
/// or if a fault leaves the bit; in some thousand rounds,
/// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
#[test]
fn landings_title_writes_and_light_refreshes_at_once() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    assert!(crate::safecopy::on());
    const LEN: usize = 24 * PAGE;
    let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    let region = title(LEN, true);
    let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
    let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
    let plain = {
        let (start, len) = (region + 700, LEN - 9000);
        let data = memory(len);
        (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
    };
    // What was last written so, by offset.
    let mut undeclared = std::collections::HashMap::new();
    let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
    let stop = AtomicBool::new(false);
    // Also when an assertion fails on one of the threads.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    // Held shared by who writes title memory, alone while it is looked at.
    let still = std::sync::RwLock::new(());
    let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
    std::thread::scope(|s| {
        for t in 0..2usize {
            let (stop, still) = (&stop, &still);
            s.spawn(move || {
                let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                let mut value = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    {
                        let _moving = still.read().unwrap();
                        for _ in 0..3 {
                            value += 1;
                            // Of each eight dwords, one a thread.
                            let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                            dword(at).store(value, Ordering::Relaxed);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
            });
        }
        // Lands flights.
        {
            let (carded, stop) = (&carded, &stop);
            s.spawn(move || {
                let _stop = Stop(stop);
                while let Ok((which, ranges, value)) = flights.recv() {
                    let c = &carded[which];
                    // Fetched: the card's bytes, behind every send so far.
                    let (after, now) = {
                        let card = c.card.lock().unwrap();
                        (card.0, card.2.clone())
                    };
                    // By piece: 64 KiB of title memory.
                    let mut pieces = Vec::new();
                    for &(from, to) in &ranges {
                        let mut at = from;
                        while at < to {
                            let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                            pieces.push((at, next, now.as_ptr() as usize + at));
                            at = next;
                        }
                    }
                    let parts: Vec<_> = pieces.chunks(3).collect();
                    crate::land::each(parts.len(), &|i| {
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; each piece once.
                        unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                        notes.flush();
                    });
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            // (The next fetch may have brought more.)
                            assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                        }
                    }
                    let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                    c.shadow.copy_back_done(&done);
                    c.card.lock().unwrap().1 = after;
                    c.flying.store(false, Ordering::Release);
                }
            });
        }
        let _stop = Stop(&stop);
        let mut random = Random(0xABCD_EF01_2345_6789);
        let check = |round: usize, random: &mut Random, quiet: bool| {
            for c in &carded {
                if c.shadow.writes_pending() {
                    let mut runs = usize::MAX;
                    assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                }
            }
            let mut ranges = Vec::new();
            for (shadow, start, len) in
                carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
            {
                // All of it, or a part; often the same part.
                let (from, n) = match random.below(3) {
                    _ if quiet => (0, len),
                    0 => (0, len),
                    1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                    _ => {
                        let from = random.below(len / 4) * 4;
                        (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                    }
                };
                ranges.push((shadow.clone(), start + from, n));
            }
            submission(&ranges, 1 + random.below(3));
            carded.iter().for_each(Carded::send);
        };
        let mut value = 1u32;
        for round in 0..rounds {
            check(round, &mut random, false);
            if exact {
                let c = &carded[0];
                let mut card = c.card.lock().unwrap();
                for _ in 0..40 {
                    value += 1;
                    let at = random.below(LEN / 32) * 32 + 4 * 6;
                    card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                    undeclared.insert(at, value);
                }
            }
            // The flight of this submission: its shaders' writes.
            for (which, c) in carded.iter().enumerate() {
                if c.flying.swap(true, Ordering::Acquire) {
                    continue;
                }
                value += 1;
                let mut ranges: Vec<(usize, usize)> = Vec::new();
                let first = random.below(6) * PAGE / 2;
                for k in 0..2 {
                    let from = first + k * 9 * PAGE + 4 * random.below(9000);
                    let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                    if from < to {
                        ranges.push((from, to));
                    }
                }
                for &(from, to) in &ranges {
                    c.shadow.writing(c.start + from, to - from);
                }
                {
                    let mut card = c.card.lock().unwrap();
                    for &(from, to) in &ranges {
                        for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                            card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                fly.send((which, ranges, value)).unwrap();
            }
            if round % 20 != 19 {
                continue;
            }
            // Still: no flight in the air, no title write.
            let _still = still.write().unwrap();
            while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                std::thread::yield_now();
            }
            check(round, &mut random, true);
            // SAFETY: the test's own memory, written by nobody now.
            let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
            let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
            for c in &carded {
                let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                let card = c.card.lock().unwrap();
                let mut side = card.2.clone();
                if c.class == carded[0].class {
                    // (They may have been landed meanwhile, by a flight
                    // that declared their range, and may not.)
                    for (&at, &value) in &undeclared {
                        let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                        assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                        side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                    }
                }
                assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
            }
            assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
        }
        drop(fly);
    });
}

/// The title's bytes put in under shader writes, for a copy of 174 MB
/// whose shader writes were declared as 40 ranges that overlap, with 12
/// pages written since. Run with `--ignored --nocapture`, and with
/// `VICTORY_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn bytes_under_overlapping_ranges() {
    const BIG: usize = 174 << 20;
    let big = title(BIG, true);
    // SAFETY (both): the test's own memory.
    unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
    let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    copy.update(big, BIG);
    copy.take_dirty();
    for i in 0..40 {
        copy.writing(big + i * 5920, BIG - i * 5920);
    }
    let mut best = f64::MAX;
    for round in 0..30 {
        for i in 0..12 {
            unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
        }
        let started = std::time::Instant::now();
        let mut runs = usize::MAX;
        assert!(!copy.merge_under_writes(big, BIG, &mut runs));
        best = best.min(started.elapsed().as_secs_f64() * 1e3);
        copy.take_dirty();
    }
    println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
}

/// A range nothing wrote is known to be as it was, at its ends too, and
/// is so no more once something wrote it.
#[test]
fn unchanged_ranges_are_known() {
    for view in [false, true] {
        let region = title(8 * PAGE, view);
        // (A page read for the first time counts as written.)
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
        let data = memory(8 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
        // Ends in the middle of pages.
        let (at, len) = (region + 500, 5 * PAGE);
        let look = |expected: bool, what: &str| {
            // The submission's one asking, which takes two ranges. (Again
            // if a submission of another test ended it.)
            let mut known = false;
            for _ in 0..100 {
                crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                known = copy.nothing_new(at, len);
                if known || !expected {
                    break;
                }
            }
            assert_eq!(known, expected, "view {view}: {what}");
            let copied = copy.update(at, len);
            crate::watch::ask_once_end();
            copied
        };
        assert_eq!(look(false, "never taken"), len);
        assert_eq!(look(true, "taken"), 0);
        assert_eq!(look(true, "taken"), 0);
        // SAFETY: the test's own memory.
        unsafe { ((region + 600) as *mut u8).write_volatile(1) };
        // (The kernel names the 4 KiB, the guards only the block.)
        assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
        assert_eq!(look(true, "taken again"), 0);
        // Outside the range, on its last page.
        // SAFETY: as above.
        unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
        assert_eq!(look(false, "written on its last page"), 500);
        // A longer range was never taken whole.
        assert!(!copy.nothing_new(region, 6 * PAGE));
    }
}

/// Of a copy in the card's memory only the dwords title memory changed go
/// up, and none beside them, not even between two in 64 bytes; a page
/// never taken goes up whole.
#[test]
fn only_what_differs_goes_up() {
    let region = title(4 * PAGE, true);
    let data = memory(4 * PAGE);
    let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
    copy.update(region, 4 * PAGE);
    assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
    // What the relay does: shader writes into title memory, and into the
    // CPU's side.
    crate::watch::landing(region + PAGE + 640, 64);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
        std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
    }
    copy.update(region, 4 * PAGE);
    let again = copy.take_dirty();
    // SAFETY: as above.
    unsafe {
        ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
        ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
        ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
        // The value that was there.
        ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
    }
    copy.update(region, 4 * PAGE);
    let written = copy.take_dirty();
    if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
        assert_eq!(again, []);
        assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
    } else {
        assert_eq!(again, [(PAGE, 2 * PAGE)]);
        assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
    }
    // SAFETY: as above.
    assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
}

/// The refreshes of a frame as run record-1 had them: 30 submissions, the
/// first with a copy for each of 4,400 ranges, the others with 60 and a
/// big copy that 55 landed pieces and 9 title writes opened, while a
/// thread lands what shaders wrote. Run with `--ignored --nocapture`,
/// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
#[test]
#[ignore]
fn frame_of_refreshes() {
    let mut random = Random(0x9876_5432_1234_5671);
    const EACH: usize = 224 << 10;
    const BIG: usize = 174 << 20;
    let watched = title(3000 * EACH, false);
    // `VICTORY_BENCH_HOLES=0`: views without holes.
    let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
    let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
    let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
    let big = title(BIG, true);
    // SAFETY: the test's own memory.
    unsafe {
        std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
        for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
            std::ptr::write_bytes(at as *mut u8, 1, PAGE);
        }
        std::ptr::write_bytes(big as *mut u8, 1, BIG);
    }
    let mut small = Vec::new();
    for i in 0..4400 {
        let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
        let data = memory(EACH);
        // The range views read, not all of the copy.
        small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
    }
    let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
    // The same memory, as another copy: what is landed is landed through
    // it, and the refreshes are of the first.
    let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
    let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
    let (mut sum, mut landing) = (0.0, 0.0);
    const FRAMES: usize = 12;
    for frame in 0..FRAMES {
        let mut took = [0f64; 2];
        for i in 0..30 {
            // The title's writes, and the relay's beside the submission.
            for _ in 0..9 {
                let at = views + random.below(1400 * EACH / 8) * 8;
                if there(at) {
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
            }
            for _ in 0..60 {
                let at = watched + random.below(3000 * EACH / 8) * 8;
                // SAFETY: the test's own memory.
                unsafe { (at as *mut u64).write_volatile(frame as u64) };
            }
            let first = random.below(BIG / PAGE - 60);
            let lands = lands.clone();
            let land = std::thread::spawn(move || {
                let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                let started = std::time::Instant::now();
                for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                    let pieces: Vec<_> =
                        pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                    let mut notes = crate::land::Notes::default();
                    // SAFETY: the bytes of `now`; nothing else lands here.
                    unsafe { lands.land_card(&pieces, 0, &mut notes) };
                    notes.flush();
                }
                started.elapsed().as_secs_f64() * 1e3
            });
            let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                small.iter().cloned().chain([heap.clone()]).collect()
            } else {
                (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
            };
            let started = std::time::Instant::now();
            submission(&ranges, 3);
            took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
            let put = land.join().unwrap();
            if frame >= 2 {
                landing += put;
            }
            heap.0.take_dirty();
        }
        if frame >= 2 {
            sum += took[0] + took[1];
            for k in 0..2 {
                best[k] = best[k].min(took[k]);
                asking[k] += took[k];
            }
        }
    }
    println!(
        "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
         others {:.2} (best {:.2}); the landing thread's puts {:.2}",
        crate::watch::light(),
        sum / (FRAMES - 2) as f64,
        asking[0] / (FRAMES - 2) as f64,
        best[0],
        asking[1] / (FRAMES - 2) as f64,
        best[1],
        landing / (FRAMES - 2) as f64,
    );
    #[cfg(feature = "diagnostics")]
    println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
}

#[test]
fn legacy_concurrent_replay_check_is_lock_free_when_prebuild_v2_is_off() {
    if crate::prebuild_v2::on() {
        return;
    }
    let Some(host) = super::host() else {
        return;
    };
    let list = host.new_list().expect("allocate test host list");
    list.close();
    // Holding `list.deferred()` on the same thread proves `is_concurrent_replay_safe()`
    // short-circuits immediately without acquiring `deferred`, `states`, `stencil_states`,
    // `twins`, or `template` (F-14).
    let _guard = list.deferred();
    assert!(!list.is_concurrent_replay_safe());
}

#[test]
fn copy_mapped_preserving_keeps_fallback_bytes_in_unmapped_holes_f06() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // Reserve 2 x 64 KiB, commit only page 0 so page 1 is an unmapped hole.
    // SAFETY: test-local virtual address reservation freed before returning.
    let base = unsafe {
        VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize
    };
    assert_ne!(base, 0);
    // SAFETY: commit page 0 within the 2-page reservation.
    let p0 = unsafe { VirtualAlloc(base as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as *mut u8 };
    assert_eq!(p0 as usize, base);
    unsafe { std::ptr::write_bytes(p0, 0x5A, PAGE) };

    let fallback = vec![0xEEu8; 2 * PAGE];
    let mut dst = vec![0x11u8; 2 * PAGE];
    let before = super::thread_source_zero_count();
    let had_hole = super::copy_mapped_preserving_from(
        dst.as_mut_ptr(),
        base as *const u8,
        fallback.as_ptr(),
        2 * PAGE,
    );
    assert!(had_hole, "uncommitted page 1 must report a sparse hole");
    assert_ne!(
        super::thread_source_zero_count(),
        before,
        "thread_source_zero_count must increment on sparse fallback"
    );
    assert!(
        dst[..PAGE].iter().all(|&b| b == 0x5A),
        "committed page 0 must copy live guest bytes"
    );
    assert!(
        dst[PAGE..].iter().all(|&b| b == 0xEE),
        "uncommitted page 1 must preserve fallback/GPU bytes instead of writing zeros (F-06)"
    );
    // SAFETY: release our test reservation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

#[test]
fn transient_zero_preserves_shadow_bytes_and_invalidates_copied_ranges_f06() {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
    let _no_cache = crate::prebuild_v2::ScopedNoCacheZeros::enable();
    let len = 2 * PAGE;
    let region = title(len, false);
    let data = memory(len);
    let shadow = Shadow::unbacked(region as u64, data, len as u64, false);

    let nothing_new_in_ask = |expected: bool, what: &str| {
        // Match `unchanged_ranges_are_known`: `watch::nothing_new()` requires an
        // active `ask_once` window; retry briefly if a parallel test ended it.
        let mut known = false;
        for _ in 0..100 {
            crate::watch::ask_once(&[(region, region + len)]);
            known = shadow.nothing_new(region, len);
            crate::watch::ask_once_end();
            if known == expected {
                break;
            }
        }
        assert_eq!(known, expected, "{what}");
    };

    // Step 1: initial clean refresh populates both `copied.pages` and `copied.ranges`.
    // SAFETY: `region` is a committed 2-page write-watched test allocation.
    unsafe {
        std::ptr::write_bytes(region as *mut u8, 0xAA, PAGE);
        std::ptr::write_bytes((region + PAGE) as *mut u8, 0xBB, PAGE);
    }
    submission(&[(shadow.clone(), region, len)], 1);
    let host_bytes = unsafe { std::slice::from_raw_parts(data, len) };
    assert!(host_bytes[..PAGE].iter().all(|&b| b == 0xAA));
    assert!(host_bytes[PAGE..].iter().all(|&b| b == 0xBB));
    nothing_new_in_ask(
        true,
        "clean refresh must establish both page and whole-range freshness",
    );

    // Step 2: write both pages (dirtying both in write-watch), then mark page 1
    // `PAGE_NOACCESS` before refresh so `ReadProcessMemory` hits the `read_sparse`
    // transient hole path while preserving write-watch dirty state deterministically.
    // SAFETY: changing protection on page 1 of our private test reservation.
    let mut old_protect = 0u32;
    unsafe {
        std::ptr::write_bytes(region as *mut u8, 0x55, PAGE);
        std::ptr::write_bytes((region + PAGE) as *mut u8, 0x77, PAGE);
        assert_ne!(
            VirtualProtect((region + PAGE) as *const _, PAGE, PAGE_NOACCESS, &mut old_protect),
            0
        );
    }
    submission(&[(shadow.clone(), region, len)], 1);

    let host_bytes = unsafe { std::slice::from_raw_parts(data, len) };
    assert!(
        host_bytes[..PAGE].iter().all(|&b| b == 0x55),
        "committed page 0 must reflect the new write"
    );
    assert!(
        host_bytes[PAGE..].iter().all(|&b| b == 0xBB),
        "transiently unmapped page 1 must preserve prior bytes instead of caching zeros (F-06)"
    );
    nothing_new_in_ask(
        false,
        "transient zero MUST invalidate both copied.pages and copied.ranges so nothing_new returns false (F-06)",
    );

    // Step 3: restore access on page 1 (without writing yet — still stale from Step 2!),
    // write fresh bytes, and verify clean automatic recovery.
    // SAFETY: restoring PAGE_READWRITE on page 1 inside our private reservation.
    unsafe {
        assert_ne!(
            VirtualProtect((region + PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old_protect),
            0
        );
    }
    nothing_new_in_ask(
        false,
        "page 1 must remain stale after protection restore until re-read cleanly (F-06)",
    );
    // SAFETY: page 1 is writable again.
    unsafe {
        std::ptr::write_bytes((region + PAGE) as *mut u8, 0xCC, PAGE);
    }
    submission(&[(shadow.clone(), region, len)], 1);
    let host_bytes = unsafe { std::slice::from_raw_parts(data, len) };
    assert!(
        host_bytes[PAGE..].iter().all(|&b| b == 0xCC),
        "page 1 must recover new guest bytes automatically once mapped"
    );
    nothing_new_in_ask(true, "remapped page 1 must re-establish freshness");

    // Step 4: deferred copy path (`host::send::take` / `ordered_put`) calls `mark_pages_stale`.
    shadow.mark_pages_stale(region + PAGE, region + len);
    nothing_new_in_ask(
        false,
        "deferred transient-zero invalidation must clear both copied.pages and copied.ranges (F-06)",
    );
}

/// Serializes tests mutating global `COHERENCE` / `on_fence_landed` with high
/// synthetic submission IDs so parallel tests cannot retire each other's
/// in-flight intervals or share `queue_sync` entries mid-test.
static TEST_COHERENCE_GLOBAL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn coherence_on_fence_landed_retires_intervals_readers_and_queue_sync_f02() {
    let _coh_guard = TEST_COHERENCE_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
    let len = PAGE;
    let base = 0x5A00_0000_0000u64;
    let d1 = memory(len);
    let d2 = memory(len);
    let d3 = memory(len);
    let writer = Shadow::unbacked(base, d1, len as u64, false);
    let default = Shadow::unbacked(base, d2, len as u64, false);
    let writer2 = Shadow::unbacked(base + 0x1_0000, d3, len as u64, false);

    // Use high private fence/submission IDs so parallel tests cannot collide.
    let sub1 = 900_000_010u64;
    let sub2 = 900_000_020u64;
    let fence_id = 0xDEAD_BEEF_1234u64;
    crate::prebuild_v2::on_fence_created(fence_id, 0);

    // 1. Producer executes Sub 10 on COMPUTE (kind = 2): publishes ExactGpuCopy
    //    at `base` and registers an in-flight reader on `[base + 0x2_0000, +len)`.
    {
        let _q = crate::prebuild_v2::enter_submit_queue(2);
        crate::prebuild_v2::note_queue_submitted(sub1);
        crate::prebuild_v2::record_submitted_gpu_write(
            &writer,
            base,
            len as u64,
            sub1,
            victory_prebuild::WriteKind::ExactGpuCopy,
        );
        crate::prebuild_v2::register_in_flight_reader(base + 0x2_0000, len as u64, sub1);
    }
    // Simulate DIRECT submitting an unrelated intermediate submission (sub1 + 5)
    // BEFORE COMPUTE issues Signal(F, 1): producer-queue attribution (N-05)
    // MUST stamp COMPUTE's signal with `sub1`, NOT DIRECT's `sub1 + 5`!
    {
        let _q = crate::prebuild_v2::enter_submit_queue(0);
        crate::prebuild_v2::note_queue_submitted(sub1 + 5);
    }
    crate::prebuild_v2::note_queue_signal(2, fence_id, 1);

    // Producer executes Sub 20 on COMPUTE (kind = 2) and signals `fence_val = 2`:
    // writes `[base + 0x1_0000, +len)` and reads `[base + 0x3_0000, +len)`.
    {
        let _q = crate::prebuild_v2::enter_submit_queue(2);
        crate::prebuild_v2::note_queue_submitted(sub2);
        crate::prebuild_v2::record_submitted_gpu_write(
            &writer2,
            base + 0x1_0000,
            len as u64,
            sub2,
            victory_prebuild::WriteKind::ExactGpuCopy,
        );
        crate::prebuild_v2::register_in_flight_reader(base + 0x3_0000, len as u64, sub2);
    }
    crate::prebuild_v2::note_queue_signal(2, fence_id, 2);

    // 2. Consumer executes on DIRECT (kind = 0) BEFORE any Wait:
    //    MUST report hazards on BOTH Sub 10 and Sub 20 (RAW + WAR).
    {
        let _q = crate::prebuild_v2::enter_submit_queue(0);
        assert!(
            crate::prebuild_v2::submission_read_requires_sync(base, len as u64, &default),
            "distinct backing overlapping in-flight GPU write must require sync (F-01/F-02)"
        );
        assert!(
            crate::prebuild_v2::submission_read_requires_sync(base, len as u64, &writer),
            "unsynchronized cross-queue read on same backing must require sync (F-02)"
        );
        assert!(
            crate::prebuild_v2::submission_write_has_reader_hazard(base + 0x2_0000, len as u64),
            "cross-queue write overlapping active in-flight reader must report WAR hazard (F-02)"
        );
        assert!(
            crate::prebuild_v2::submission_read_requires_sync(
                base + 0x1_0000,
                len as u64,
                &writer2
            ),
            "unsynchronized Sub 20 cross-queue write must require sync"
        );
    }

    // 3. N-05 critical over-sync check: DIRECT waits ONLY on `fence_val = 1`!
    //    Must sync ONLY up to Sub 10 (`min(host_sub)` for `v >= 1`), NEVER
    //    granting sync authority for future Sub 20 (`fence_val = 2`)!
    crate::prebuild_v2::note_queue_wait(0, fence_id, 1);
    {
        let _q = crate::prebuild_v2::enter_submit_queue(0);
        assert!(
            !crate::prebuild_v2::submission_read_requires_sync(base, len as u64, &writer),
            "Wait(F, 1) must clear Sub 10 same-backing cross-queue hazard"
        );
        assert!(
            crate::prebuild_v2::submission_read_requires_sync(base, len as u64, &default),
            "distinct backing still requires sync until producer lands"
        );
        assert!(
            !crate::prebuild_v2::submission_write_has_reader_hazard(base + 0x2_0000, len as u64),
            "Wait(F, 1) must clear Sub 10 WAR reader hazard"
        );
        assert!(
            crate::prebuild_v2::submission_read_requires_sync(
                base + 0x1_0000,
                len as u64,
                &writer2
            ),
            "Wait(F, 1) MUST NOT falsely synchronize future Signal(F, 2) / Sub 20 RAW hazard (N-05)"
        );
        assert!(
            crate::prebuild_v2::submission_write_has_reader_hazard(base + 0x3_0000, len as u64),
            "Wait(F, 1) MUST NOT falsely clear future Signal(F, 2) / Sub 20 WAR hazard (N-05)"
        );
    }

    // 4. Waiting on `fence_val = 2` now clears Sub 20 as well.
    crate::prebuild_v2::note_queue_wait(0, fence_id, 2);
    {
        let _q = crate::prebuild_v2::enter_submit_queue(0);
        assert!(
            !crate::prebuild_v2::submission_read_requires_sync(
                base + 0x1_0000,
                len as u64,
                &writer2
            ),
            "Wait(F, 2) must synchronize Sub 20 same-backing read"
        );
        assert!(
            !crate::prebuild_v2::submission_write_has_reader_hazard(base + 0x3_0000, len as u64),
            "Wait(F, 2) must clear Sub 20 WAR reader hazard"
        );
    }

    // 5. `on_fence_landed(sub2)` (actual `bury()` path) MUST unconditionally
    //    retire intervals and readers even when `LeaseManager::in_flight` is empty (F-02).
    crate::prebuild_v2::on_fence_landed(sub2);
    crate::prebuild_v2::on_fence_released(fence_id);
    {
        let _q = crate::prebuild_v2::enter_submit_queue(0);
        assert!(
            !crate::prebuild_v2::submission_read_requires_sync(base, len as u64, &default),
            "on_fence_landed MUST unconditionally retire completed CoherenceTracker intervals (F-02)"
        );
    }
    crate::prebuild_v2::on_shadow_retired(writer.id());
    crate::prebuild_v2::on_shadow_retired(default.id());
    crate::prebuild_v2::on_shadow_retired(writer2.id());
}

#[test]
fn fence_provenance_retains_hazards_on_retired_multiproducer_cpu_repeated_and_same_kind_queues_r3_2() {
    let _coh_guard = TEST_COHERENCE_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
    let len = PAGE;
    let base = 0x5C00_0000_0000u64;
    let mk = |off: u64| Shadow::unbacked(base + off, memory(len), len as u64, false);

    // Case A (R3-2a): Retired prior Signal(F, 1) (Sub 10) + future in-flight Signal(F, 2) (Sub 20)
    // -> Wait(F, 1) MUST NOT grant synchronization authority for Sub 20!
    {
        let w1 = mk(0);
        let w2 = mk(0x1_0000);
        let f_retired = 0xFA01_0001u64;
        crate::prebuild_v2::on_fence_created(f_retired, 0);
        let sub10 = 910_000_010u64;
        let sub20 = 910_000_020u64;
        {
            let _q = crate::prebuild_v2::enter_submit_queue(2);
            crate::prebuild_v2::note_queue_submitted(sub10);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w1,
                base,
                len as u64,
                sub10,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        crate::prebuild_v2::note_queue_signal(2, f_retired, 1);
        // Sub 10 lands and retires Signal(F, 1), recording external_or_retired_max = 1.
        crate::prebuild_v2::on_fence_landed(sub10);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(2);
            crate::prebuild_v2::note_queue_submitted(sub20);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w2,
                base + 0x1_0000,
                len as u64,
                sub20,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
            crate::prebuild_v2::register_in_flight_reader(base + 0x2_0000, len as u64, sub20);
        }
        crate::prebuild_v2::note_queue_signal(2, f_retired, 2);

        // DIRECT executes Wait(F, 1) (already satisfied by retired Sub 10):
        // Sub 20 MUST remain hazardous for BOTH RAW (including RELAY=2 cross-queue) AND WAR!
        crate::prebuild_v2::note_queue_wait(0, f_retired, 1);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(base + 0x1_0000, len as u64, &w2),
                "Wait(F, 1) after retired Signal(F, 1) MUST NOT clear future Sub 20 RAW hazard (R3-2)"
            );
            assert!(
                crate::prebuild_v2::submission_read_requires_cross_queue_sync(
                    base + 0x1_0000,
                    len as u64
                ),
                "RELAY=2 cross-queue check MUST retain hazard for uncompleted Sub 20 (R3-2)"
            );
            assert!(
                crate::prebuild_v2::submission_write_has_reader_hazard(base + 0x2_0000, len as u64),
                "Wait(F, 1) after retired Signal(F, 1) MUST NOT clear future Sub 20 WAR hazard (R3-2)"
            );
        }
        crate::prebuild_v2::on_fence_landed(sub20);
        crate::prebuild_v2::on_fence_released(f_retired);
        crate::prebuild_v2::on_shadow_retired(w1.id());
        crate::prebuild_v2::on_shadow_retired(w2.id());
    }

    // Case B (R3-2b): Multi-producer shared fence: COPY Signal(F, 1) Sub 30 +
    // COMPUTE Signal(F, 2) Sub 40 -> DIRECT Wait(F, 1) is ambiguous (either
    // producer could satisfy >= 1 out of order) and MUST retain BOTH hazards!
    {
        let w_copy = mk(0x3_0000);
        let w_comp = mk(0x4_0000);
        let f_shared = 0xFA02_0002u64;
        crate::prebuild_v2::on_fence_created(f_shared, 0);
        let sub30 = 910_000_030u64;
        let sub40 = 910_000_040u64;
        {
            let _q = crate::prebuild_v2::enter_submit_queue(3);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_copy,
                base + 0x3_0000,
                len as u64,
                sub30,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        crate::prebuild_v2::note_queue_signal_at(3, f_shared, 1, sub30);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(2);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_comp,
                base + 0x4_0000,
                len as u64,
                sub40,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        crate::prebuild_v2::note_queue_signal_at(2, f_shared, 2, sub40);

        crate::prebuild_v2::note_queue_wait(0, f_shared, 1);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x4_0000,
                    len as u64,
                    &w_comp
                ),
                "multi-producer Wait(F, 1) MUST NOT falsely sync COMPUTE Sub 40 (R3-2)"
            );
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x3_0000,
                    len as u64,
                    &w_copy
                ),
                "ambiguous multi-producer Wait(F, 1) must conservatively retain COPY Sub 30 hazard (R3-2)"
            );
        }
        // Unambiguous Wait(F, 2) only matches COMPUTE (sole live producer with v >= 2):
        crate::prebuild_v2::note_queue_wait(0, f_shared, 2);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                !crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x4_0000,
                    len as u64,
                    &w_comp
                ),
                "unambiguous Wait(F, 2) must sync COMPUTE Sub 40"
            );
        }
        crate::prebuild_v2::on_fence_landed(sub40);
        crate::prebuild_v2::on_fence_released(f_shared);
        crate::prebuild_v2::on_shadow_retired(w_copy.id());
        crate::prebuild_v2::on_shadow_retired(w_comp.id());
    }

    // Helper invoking COM IUnknown::Release (vtable slot 2) on a live Victory COM object.
    let com_release = |obj: crate::object::This| -> u32 {
        // SAFETY: `obj` is a live Victory COM object created via `queue::create`/`fence::create`.
        unsafe {
            let vtbl = *(obj.cast::<*const *const ()>());
            let rel: extern "system" fn(crate::object::This) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            rel(obj)
        }
    };

    // Case C (R3-2c): Real `fence::create(..., initial = 5, ...)` AND real CPU
    // `fence::signal(fence, 10)` -> Wait(F, 5) and Wait(F, 10) MUST NOT sync GPU Sub 50!
    {
        let w_cpu = mk(0x5_0000);
        let mut f_cpu: crate::object::This = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                5, // non-zero initial value!
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut f_cpu,
            ),
            crate::object::S_OK
        );
        let f_cpu_id = crate::fence::test_fence_id(f_cpu);
        assert_ne!(f_cpu_id, 0);
        let sub50 = 910_000_050u64;
        {
            let _q = crate::prebuild_v2::enter_submit_queue(2);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_cpu,
                base + 0x5_0000,
                len as u64,
                sub50,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        crate::prebuild_v2::note_queue_signal_at(2, f_cpu_id, 5, sub50);
        crate::prebuild_v2::note_queue_wait(0, f_cpu_id, 5);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x5_0000,
                    len as u64,
                    &w_cpu
                ),
                "non-zero initial fence value 5 makes Wait(F, 5) ambiguous; MUST retain Sub 50 hazard (R3-2)"
            );
        }
        // Real CPU ID3D12Fence::Signal(10) + GPU Signal(F, 10) & Signal(F, 12):
        assert_eq!(crate::fence::signal(f_cpu, 10), crate::object::S_OK);
        crate::prebuild_v2::note_queue_signal_at(2, f_cpu_id, 10, sub50);
        crate::prebuild_v2::note_queue_signal_at(2, f_cpu_id, 12, sub50);
        crate::prebuild_v2::note_queue_wait(0, f_cpu_id, 10);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x5_0000,
                    len as u64,
                    &w_cpu
                ),
                "CPU Fence::Signal(10) makes Wait(F, 10) provenance ambiguous; MUST retain Sub 50 hazard (R3-2)"
            );
        }
        crate::prebuild_v2::on_fence_landed(sub50);
        assert_eq!(com_release(f_cpu), 0);
        assert!(!crate::prebuild_v2::test_has_fence_provenance(f_cpu_id));
        crate::prebuild_v2::on_shadow_retired(w_cpu.id());
    }

    // Case D: Repeated fence value Signal(F, 1) at Sub 60 AND Sub 65 on same
    // producer -> Wait(F, 1) syncs ONLY at most Sub 60, keeping Sub 65 hazardous!
    {
        let w_rep1 = mk(0x6_0000);
        let w_rep2 = mk(0x7_0000);
        let f_rep = 0xFA04_0004u64;
        crate::prebuild_v2::on_fence_created(f_rep, 0);
        let sub60 = 910_000_060u64;
        let sub65 = 910_000_065u64;
        {
            let _q = crate::prebuild_v2::enter_submit_queue(2);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_rep1,
                base + 0x6_0000,
                len as u64,
                sub60,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_rep2,
                base + 0x7_0000,
                len as u64,
                sub65,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        crate::prebuild_v2::note_queue_signal_at(2, f_rep, 1, sub60);
        crate::prebuild_v2::note_queue_signal_at(2, f_rep, 1, sub65);
        crate::prebuild_v2::note_queue_wait(0, f_rep, 1);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(0);
            assert!(
                !crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x6_0000,
                    len as u64,
                    &w_rep1
                ),
                "Wait(F, 1) must sync earliest repeated Signal(F, 1) Sub 60"
            );
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x7_0000,
                    len as u64,
                    &w_rep2
                ),
                "Wait(F, 1) MUST NOT falsely sync later repeated Signal(F, 1) Sub 65 (R3-2)"
            );
        }
        crate::prebuild_v2::on_fence_landed(sub65);
        crate::prebuild_v2::on_fence_released(f_rep);
        crate::prebuild_v2::on_shadow_retired(w_rep1.id());
        crate::prebuild_v2::on_shadow_retired(w_rep2.id());
    }

    // Case E: Two distinct guest queues of the SAME D3D12 type (two DIRECT queues)
    // created via `queue::create` MUST receive distinct queue identities, isolate
    // `LAST_SUBMISSION_BY_QUEUE`, and retain cross-queue hazards until waited!
    {
        let desc = crate::queue::QueueDesc {
            kind: 0, // D3D12_COMMAND_LIST_TYPE_DIRECT
            priority: 0,
            flags: 0,
            nodes: 1,
        };
        let mut q1: crate::object::This = std::ptr::null();
        let mut q2: crate::object::This = std::ptr::null();
        let mut fence: crate::object::This = std::ptr::null();
        assert_eq!(
            crate::queue::create(
                std::ptr::null(),
                &desc,
                &crate::queue::QUEUE_IIDS[0],
                &mut q1,
            ),
            crate::object::S_OK
        );
        assert_eq!(
            crate::queue::create(
                std::ptr::null(),
                &desc,
                &crate::queue::QUEUE_IIDS[0],
                &mut q2,
            ),
            crate::object::S_OK
        );
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence,
            ),
            crate::object::S_OK
        );
        let id1 = crate::queue::test_queue_id(q1 as usize);
        let id2 = crate::queue::test_queue_id(q2 as usize);
        let fid = crate::fence::test_fence_id(fence);
        assert!(id1 >= 16 && id2 >= 16 && id1 != id2, "two DIRECT queues must get distinct IDs: {id1} vs {id2}");
        assert_ne!(fid, 0);

        let w_q1 = mk(0x8_0000);
        let sub70 = 910_000_070u64;
        let sub75 = 910_000_075u64;
        {
            let _q = crate::prebuild_v2::enter_submit_queue(id1);
            crate::prebuild_v2::note_queue_submitted(sub70);
            crate::prebuild_v2::record_submitted_gpu_write(
                &w_q1,
                base + 0x8_0000,
                len as u64,
                sub70,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
        }
        // Second DIRECT queue submits Sub 75 before Q1 signals -> Q1's Signal(F, 1)
        // must still be attributed to Q1's own Sub 70!
        {
            let _q = crate::prebuild_v2::enter_submit_queue(id2);
            crate::prebuild_v2::note_queue_submitted(sub75);
        }
        crate::prebuild_v2::note_queue_signal(id1, fid, 1);

        // Before Wait, Q2 (same DIRECT type!) MUST see Q1's Sub 70 as an
        // unsynchronized cross-queue hazard (including RELAY=2 check)!
        {
            let _q = crate::prebuild_v2::enter_submit_queue(id2);
            assert!(
                crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x8_0000,
                    len as u64,
                    &w_q1
                ),
                "two distinct DIRECT queues without fence Wait must report cross-queue hazard (R3-2)"
            );
            assert!(
                crate::prebuild_v2::submission_read_requires_cross_queue_sync(
                    base + 0x8_0000,
                    len as u64
                ),
                "RELAY=2 cross-queue check must separate distinct DIRECT queues (R3-2)"
            );
        }
        // After Q2 executes Wait(F, 1), Q1 Sub 70 is synchronized on Q2!
        crate::prebuild_v2::note_queue_wait(id2, fid, 1);
        {
            let _q = crate::prebuild_v2::enter_submit_queue(id2);
            assert!(
                !crate::prebuild_v2::submission_read_requires_sync(
                    base + 0x8_0000,
                    len as u64,
                    &w_q1
                ),
                "after Wait(F, 1), Q2 must be synchronized with Q1 Sub 70 (R3-2)"
            );
        }
        crate::prebuild_v2::on_fence_landed(sub75);
        crate::prebuild_v2::on_shadow_retired(w_q1.id());
        assert_eq!(com_release(fence), 0);
        assert_eq!(com_release(q2), 0);
        assert_eq!(com_release(q1), 0);
    }
}

#[test]
fn concurrent_replay_safe_rejects_uav_writes_before_early_returns_f09() {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = super::host() else {
        return;
    };
    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();

    let list = host.new_list().expect("host list");
    list.close();
    assert!(
        list.is_concurrent_replay_safe(),
        "empty immutable list under V2 should be concurrent-replay safe"
    );

    // Exercise the REAL `Shadow::gpu_writes` early-return path (`self.place.is_some()`):
    // build a genuine D3D12 placed buffer on WARP, wrap it in `Shadow::test_placed`,
    // and verify `gpu_writes` leaves `deferred.copies` empty while STILL marking
    // `has_gpu_uav_write == true` and disqualifying concurrent replay (F-09).
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: PAGE as u64,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: valid 64 KiB default buffer heap on live WARP device.
    unsafe { host.device.CreateHeap(&heap_desc, &mut heap) }.expect("WARP placed heap");
    let heap = heap.expect("WARP heap");
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: PAGE as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: valid 64 KiB placed UAV buffer inside `heap`.
    unsafe {
        host.device.CreatePlacedResource(
            &heap,
            0,
            &buf_desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    }
    .expect("WARP placed buffer");
    let buffer = buffer.expect("WARP placed buffer");
    // SAFETY: live D3D12 buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let start = 0x5B00_0000_0000u64;
    let placed_shadow = Shadow::test_placed(
        crate::inplace::Placed {
            buffer,
            heap,
            gpu,
            bias: 0,
        },
        start,
        PAGE as u64,
    );

    list.reset();
    placed_shadow.gpu_writes(&list, start, PAGE as u64);
    assert!(
        list.deferred().copies.is_empty(),
        "in-place Shadow::gpu_writes must hit the self.place.is_some() early return without pushing Step::GpuWrite"
    );
    list.close();
    assert!(
        !list.is_concurrent_replay_safe(),
        "in-place Shadow::gpu_writes early return MUST disqualify concurrent replay (F-09)"
    );

    // Also verify reset clears the flag cleanly for subsequent immutable reuse.
    list.reset();
    list.close();
    assert!(list.is_concurrent_replay_safe());
}

#[test]
fn watch_range_planner_preserves_adjacent_virtualalloc_reservations_f13() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();

    // Allocate a 64 KiB write-watched reservation `r1` and try to place a second
    // distinct reservation `r2` (WITHOUT `MEM_WRITE_WATCH`) directly adjacent at
    // `r1 + PAGE`.
    // SAFETY: private 64 KiB test allocation.
    let r1 = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize
    };
    assert_ne!(r1, 0);
    // Attempt an exact adjacent non-write-watched reservation at `r1 + PAGE`.
    // SAFETY: hint address only; OS returns null if occupied.
    let r2 = unsafe {
        VirtualAlloc(
            (r1 + PAGE) as *const _,
            PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        ) as usize
    };

    // 1. Planner MUST keep touching 64 KiB ranges separate (`a == last.1`) while
    //    coalescing strictly overlapping ranges inside `r1`, AND drop its lock
    //    immediately into a caller-owned Vec (N-08).
    let mut planned = Vec::new();
    crate::prebuild_v2::plan_watch_ranges_into(
        [
            (r1, r1 + 4096 * 10),
            (r1 + 4096 * 6, r1 + PAGE),
            (r1 + PAGE, r1 + 2 * PAGE),
        ],
        &mut planned,
    );
    assert_eq!(
        planned.as_slice(),
        &[(r1, r1 + PAGE), (r1 + PAGE, r1 + 2 * PAGE)],
        "WatchRangePlanner must merge strictly overlapping ranges inside r1 without merging across the r1|r2 64 KiB boundary (F-13)"
    );

    // 2. N-08 strictly overlapping cross-boundary poisoning regression:
    //    Feed `S_valid = [r1, r1 + PAGE)` AND strictly overlapping cross-boundary
    //    `S_cross = [r1 + PAGE/2, r1 + PAGE + PAGE/2)` crossing into `r2` (or
    //    unmapped space). Win32 `AllocationBase` splitting MUST keep `[r1, r1 + PAGE)`
    //    isolated from `r1 + PAGE..` so `GetWriteWatch` on `r1` is NEVER poisoned!
    let mut cross_planned = Vec::new();
    crate::prebuild_v2::plan_watch_ranges_into(
        [
            (r1, r1 + PAGE),
            (r1 + PAGE / 2, r1 + PAGE + PAGE / 2),
        ],
        &mut cross_planned,
    );
    assert!(
        cross_planned.len() >= 2,
        "strictly overlapping cross-reservation span MUST split at Win32 AllocationBase boundary {:#x}: got {cross_planned:#x?} (N-08/R3-1/R4-1)",
        r1 + PAGE
    );
    assert_eq!(
        cross_planned[0],
        (r1, r1 + PAGE),
        "r1 write-watched span must coalesce within its own reservation and stop at Win32 AllocationBase boundary {:#x} (N-08/R3-1/R4-1)",
        r1 + PAGE
    );
    assert_eq!(
        cross_planned.last().unwrap().1,
        r1 + PAGE + PAGE / 2,
        "planned ranges must completely cover through end {:#x} (R4-1)",
        r1 + PAGE + PAGE / 2
    );
    for &(a, b) in &cross_planned {
        assert!(a < b, "planned range ({a:#x}, {b:#x}) must be non-empty (R4-1)");
    }
    for pair in cross_planned.windows(2) {
        assert!(
            pair[0].0 < pair[1].0 && pair[0].1 == pair[1].0,
            "planned ranges must be strictly ascending, non-overlapping, and gap-free: {pair:#x?} in {cross_planned:#x?} (R3-1/R4-1)"
        );
    }
    assert!(
        cross_planned[1..]
            .iter()
            .all(|&(a, b)| a >= r1 + PAGE && b <= r1 + PAGE + PAGE / 2),
        "tail spans must stay isolated past AllocationBase boundary {:#x}: {cross_planned:#x?} (N-08/R4-1)",
        r1 + PAGE
    );
    if r2 != 0 {
        assert_eq!(r2, r1 + PAGE);
        assert_eq!(
            cross_planned.as_slice(),
            &[(r1, r1 + PAGE), (r1 + PAGE, r1 + PAGE + PAGE / 2)],
            "when adjacent VirtualAlloc r2 succeeded at {:#x}, planner must emit exact 2-entry ascending split (N-08/R3-1/R4-1)",
            r1 + PAGE
        );
    }

    // 3. Prime baseline copy, write a byte into `r1`, pass `cross_planned` into
    //    `watch::ask_once`, and verify `r1`'s dirty write is observed and clean
    //    second poll copies 0 bytes (write-watch did NOT degrade or refuse).
    let data = memory(PAGE);
    let shadow = Shadow::unbacked(r1 as u64, data, PAGE as u64, false);
    shadow.update(r1, PAGE);
    // SAFETY: `r1` is a committed 64 KiB write-watched page.
    unsafe { (r1 as *mut u8).write_volatile(0xA5) };
    crate::watch::ask_once(&cross_planned);
    let copied = shadow.update(r1, PAGE);
    crate::watch::ask_once_end();
    assert!(
        copied > 0,
        "dirty page in r1 must be copied without GetWriteWatch poisoning from S_cross (F-13/N-08)"
    );
    // SAFETY: `data` holds `PAGE` bytes refreshed from `r1`.
    assert_eq!(
        unsafe { *data },
        0xA5,
        "write-watch ask_once over AllocationBase-split ranges must succeed for r1 (N-08)"
    );
    crate::watch::ask_once(&cross_planned);
    let clean_copied = shadow.update(r1, PAGE);
    crate::watch::ask_once_end();
    assert_eq!(
        clean_copied, 0,
        "clean second poll over r1 must stay write-watched and copy 0 bytes (F-13/N-08)"
    );

    // SAFETY: release private test allocations.
    if r2 != 0 {
        unsafe { VirtualFree(r2 as *mut _, 0, MEM_RELEASE) };
    }
    unsafe { VirtualFree(r1 as *mut _, 0, MEM_RELEASE) };
}

#[test]
fn fold_unifies_close_time_prep_under_prebuild_v2_f11() {
    let Some(host) = super::host() else {
        return;
    };
    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
    assert!(
        super::fold::on(),
        "VICTORY_PREBUILD_V2=1 must activate unified close-time Fold so all 4 Host::submit passes share one summary (F-11)"
    );
    let len = PAGE;
    let region = title(len, false);
    let data = memory(len);
    let shadow = Shadow::unbacked(region as u64, data, len as u64, false);
    let list = host.new_list().expect("host list");
    shadow.refresh(&list, region as u64, 4096);
    shadow.refresh(&list, (region + 4096) as u64, 4096);
    list.close();
    assert!(
        list.deferred().fold.is_some(),
        "HostList::close() must populate unified Fold once under VICTORY_PREBUILD_V2=1 (F-11)"
    );
}
