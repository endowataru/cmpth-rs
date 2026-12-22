//! Duties whose run waits: a [`cmpth::SyncWaitingDuty`]'s run is a task
//! that suspends while it waits, and an [`cmpth::AsyncWaitingDuty`]'s a
//! future whose segments any runner runs; the other duties keep running
//! meanwhile, with no pool of the program's own.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, BlockOnSystem, DutyClock, DutyHandleLike, DutyService, DutySystem, ParkDualTaskSystem, StackfulSyncSystem, WaitingDutySystem};
use cmpth::traits::StackfulMutex;

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

#[test]
fn waiting_duty_suspends() {
    // A plain duty, every 100 us.
    let polls = Arc::new(AtomicU64::new(0));
    let p2 = Arc::clone(&polls);
    let plain = D::register(Some(<D as DutyService>::Clock::now()), duty_fn(move |now| {
        p2.fetch_add(1, Ordering::Relaxed);
        Some(now + Duration::from_micros(100))
    }));

    // A waiting duty: once, sleeps 50 ms (a lock taken across the wait),
    // and records how many plain polls ran meanwhile.
    let lock: Arc<<Sys as StackfulSyncSystem>::Mutex<u64>> = Arc::new(StackfulMutex::new(0));
    let (l2, p3) = (Arc::clone(&lock), Arc::clone(&polls));
    let during = Arc::new(AtomicU64::new(u64::MAX));
    let d2 = Arc::clone(&during);
    let waiting = Sys::register_sync_waiting(Some(<D as DutyService>::Clock::now()), duty_fn(move |_now| {
        let mut g = l2.lock();
        let before = p3.load(Ordering::Relaxed);
        Sys::block_on(Sys::sleep(Duration::from_millis(50)));
        *g += 1;
        d2.store(p3.load(Ordering::Relaxed) - before, Ordering::Relaxed);
        None
    }));
    let t0 = Instant::now();
    while during.load(Ordering::Relaxed) == u64::MAX {
        assert!(t0.elapsed() < Duration::from_secs(5), "the waiting duty never finished");
        std::thread::sleep(Duration::from_millis(1));
    }
    let n = during.load(Ordering::Relaxed);
    // About 500 at 100 us; a stalled keeper would give 0.
    assert!(n >= 20, "{n} plain polls while the waiting duty waited");
    assert_eq!(*lock.lock(), 1);
    // The run is counted after it returns, a little after `during`.
    let t0 = Instant::now();
    while waiting.stats().keeper_polls == 0 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(waiting.stats().keeper_polls, 1);
    drop(waiting);
    drop(plain);
}

/// The waiting duty's task waits for a lock that a task of the program's
/// own pool (the same system) holds: the unlock from that pool wakes it in
/// the keeper's pool, never in the program's.
#[test]
fn waiting_duty_stays_in_its_pool() {
    use cmpth::{SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
    use std::sync::atomic::AtomicBool;
    let lock: Arc<<Sys as StackfulSyncSystem>::Mutex<u64>> = Arc::new(StackfulMutex::new(0));
    let held = Arc::new(AtomicBool::new(false));
    let threads = Arc::new(std::sync::Mutex::new(None));
    let (l2, h2, t2) = (Arc::clone(&lock), Arc::clone(&held), Arc::clone(&threads));
    let waiting = Sys::register_sync_waiting(None, duty_fn(move |_now| {
        let before = std::thread::current().id();
        while !h2.load(Ordering::Acquire) {
            Sys::block_on(Sys::sleep(Duration::from_micros(100)));
        }
        let mut g = l2.lock();
        *g += 1;
        *t2.lock().unwrap() = Some((before, std::thread::current().id()));
        None
    }));
    let (l3, h3) = (Arc::clone(&lock), Arc::clone(&held));
    let w = Arc::new(waiting);
    let w2 = Arc::clone(&w);
    Sys::builder().workers(2).run(move || {
        let hs: Vec<_> = (0..4)
            .map(|i| {
                let (l, h, w) = (Arc::clone(&l3), Arc::clone(&h3), Arc::clone(&w2));
                Sys::spawn(move || {
                    if i == 0 {
                        let g = l.lock();
                        h.store(true, Ordering::Release);
                        w.request(<D as DutyService>::Clock::now());
                        let t = Instant::now();
                        while t.elapsed() < Duration::from_millis(20) {
                            Sys::yield_now();
                        }
                        drop(g);
                    }
                    // Keep the pool busy with lock traffic meanwhile.
                    let t = Instant::now();
                    while t.elapsed() < Duration::from_millis(40) {
                        *l.lock() += 0;
                        Sys::yield_now();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
    });
    let t0 = Instant::now();
    while threads.lock().unwrap().is_none() {
        assert!(t0.elapsed() < Duration::from_secs(5), "the waiting duty never got the lock");
        std::thread::sleep(Duration::from_millis(1));
    }
    let (before, after) = threads.lock().unwrap().unwrap();
    assert_eq!(before, after, "the waiting duty resumed on another pool's thread");
    drop(w);
}

/// An async waiting duty: one run sleeps twice; the plain duty keeps
/// running meanwhile, and the run's segments are woken by its waker,
/// without requests.
#[test]
fn async_waiting_duty_segments() {
    use cmpth::{AsyncWaitingDuty, DutyBase};
    struct Twice {
        segs_done: Arc<AtomicU64>,
        polls: Arc<AtomicU64>,
        during: Arc<AtomicU64>,
    }
    impl DutyBase for Twice {
        type Time = Instant;
    }
    impl AsyncWaitingDuty for Twice {
        fn run(self: Arc<Self>, _now: Instant) -> impl std::future::Future<Output = Option<Instant>> + Send + 'static {
            async move {
                let before = self.polls.load(Ordering::Relaxed);
                Sys::sleep(Duration::from_millis(20)).await;
                self.segs_done.fetch_add(1, Ordering::Relaxed);
                Sys::sleep(Duration::from_millis(20)).await;
                self.segs_done.fetch_add(1, Ordering::Relaxed);
                self.during.store(self.polls.load(Ordering::Relaxed) - before, Ordering::Relaxed);
                None
            }
        }
    }
    let polls = Arc::new(AtomicU64::new(0));
    let p2 = Arc::clone(&polls);
    let plain = D::register(Some(<D as DutyService>::Clock::now()), duty_fn(move |now| {
        p2.fetch_add(1, Ordering::Relaxed);
        Some(now + Duration::from_micros(100))
    }));
    let segs_done = Arc::new(AtomicU64::new(0));
    let during = Arc::new(AtomicU64::new(u64::MAX));
    let h = D::register_async_waiting(
        Some(<D as DutyService>::Clock::now()),
        Twice { segs_done: Arc::clone(&segs_done), polls: Arc::clone(&polls), during: Arc::clone(&during) },
    );
    let t0 = Instant::now();
    while during.load(Ordering::Relaxed) == u64::MAX {
        assert!(t0.elapsed() < Duration::from_secs(5), "the async run never finished ({} segments)", segs_done.load(Ordering::Relaxed));
        std::thread::sleep(Duration::from_millis(1));
    }
    let n = during.load(Ordering::Relaxed);
    // Hundreds at 100 us; a loaded CI machine's timers manage about 20.
    // That it runs at all shows the waiting run does not hold it up.
    assert!(n >= 3, "{n} plain polls during the async run");
    // Three segments: start, after each sleep.  The last is counted after
    // it returns, a little after `during`.
    let t0 = Instant::now();
    while h.stats().keeper_polls + h.stats().worker_polls < 3 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let st = h.stats();
    assert_eq!(st.keeper_polls + st.worker_polls, 3, "{st:?}");
    // Done, and it named no next run: it stays still.
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(h.stats().keeper_polls + h.stats().worker_polls, 3);
    drop(h);
    drop(plain);
}
