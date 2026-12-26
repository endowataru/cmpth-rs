//! Duties whose run waits: a [`cmpth::SyncWaitingDuty`]'s run is a task
//! that suspends while it waits, and an [`cmpth::AsyncWaitingDuty`]'s a
//! future whose segments any runner runs; the other duties keep running
//! meanwhile, with no pool of the program's own.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, BlockOnSystem, DutyClock, DutyHandleLike, DutyService, DutySystem, ParkDualTaskSystem, StackfulSyncSystem, WaitingDutySystem};
use cmpth::traits::StackfulMutex;

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

/// How long a run waits for the other one, on however slow a machine.
const MEET_LIMIT: Duration = Duration::from_secs(5);

/// One of two runs that must wait at once: wait, by `sleep`, until the
/// other has started as well.  False if it never did.
fn meet(started: &AtomicU32, sleep: impl Fn()) -> bool {
    started.fetch_add(1, Ordering::AcqRel);
    let t0 = Instant::now();
    while started.load(Ordering::Acquire) < 2 {
        if t0.elapsed() > MEET_LIMIT {
            return false;
        }
        sleep();
    }
    true
}

#[test]
fn waiting_duty_suspends() {
    // A plain duty, every 100 us.
    let polls = Arc::new(AtomicU64::new(0));
    let p2 = Arc::clone(&polls);
    let plain = D::register(Some(<D as DutyService>::Clock::now()), duty_fn(move |now| {
        p2.fetch_add(1, Ordering::Relaxed);
        Some(now + Duration::from_micros(100))
    }));

    // A waiting duty: once, sleeps 50 ms and on until 20 plain polls ran
    // meanwhile (a lock taken across the wait), and records how many did. No
    // number of polls is sure to fit in a given time on a busy machine.
    let lock: Arc<<Sys as StackfulSyncSystem>::Mutex<u64>> = Arc::new(StackfulMutex::new(0));
    let (l2, p3) = (Arc::clone(&lock), Arc::clone(&polls));
    let during = Arc::new(AtomicU64::new(u64::MAX));
    let d2 = Arc::clone(&during);
    let waiting = Sys::register_sync_waiting(Some(<D as DutyService>::Clock::now()), duty_fn(move |_now| {
        let mut g = l2.lock();
        let before = p3.load(Ordering::Relaxed);
        let t0 = Instant::now();
        loop {
            Sys::block_on(Sys::sleep(Duration::from_millis(50)));
            if p3.load(Ordering::Relaxed) - before >= 20 || t0.elapsed() > Duration::from_secs(4) {
                break;
            }
        }
        *g += 1;
        d2.store(p3.load(Ordering::Relaxed) - before, Ordering::Relaxed);
        None
    }));
    let t0 = Instant::now();
    while during.load(Ordering::Relaxed) == u64::MAX {
        assert!(t0.elapsed() < Duration::from_secs(20), "the waiting duty never finished");
        std::thread::sleep(Duration::from_millis(1));
    }
    let n = during.load(Ordering::Relaxed);
    // A stalled keeper would give 0.
    assert!(n >= 20, "{n} plain polls while the waiting duty waited");
    assert_eq!(*lock.lock(), 1);
    // The run is counted after it returns, a little after `during`.
    let t0 = Instant::now();
    while waiting.stats().keeper_polls + waiting.stats().worker_polls == 0 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let st = waiting.stats();
    assert_eq!(st.keeper_polls + st.worker_polls, 1, "{st:?}");
    drop(waiting);
    drop(plain);
}

/// The waiting duty's task waits for a lock that a task of the program's
/// pool holds: its run is a task of that pool (or, if the keeper is
/// seated elsewhere, of a pool of its own), and the unlock resumes it
/// there.  It must finish, with the lock taken.
#[test]
fn waiting_duty_takes_a_pool_lock() {
    use cmpth::{SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
    use std::sync::atomic::AtomicBool;
    let lock: Arc<<Sys as StackfulSyncSystem>::Mutex<u64>> = Arc::new(StackfulMutex::new(0));
    let held = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let (l2, h2, d2) = (Arc::clone(&lock), Arc::clone(&held), Arc::clone(&done));
    let waiting = Sys::register_sync_waiting(None, duty_fn(move |_now| {
        while !h2.load(Ordering::Acquire) {
            Sys::block_on(Sys::sleep(Duration::from_micros(100)));
        }
        let mut g = l2.lock();
        *g += 1;
        d2.store(true, Ordering::Release);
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
    while !done.load(Ordering::Acquire) {
        assert!(t0.elapsed() < Duration::from_secs(5), "the waiting duty never got the lock");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(*lock.lock(), 1);
    drop(w);
}

static OWN: cmpth::DutyRegistry = cmpth::DutyRegistry::new(cmpth::DutyOptions::DEFAULT);

/// A registry of this test's own: its keeper sits in this test's pool.
pub struct OwnDuties;
impl cmpth::DutyDomain for OwnDuties {
    type Clock = cmpth::StdClock;
    fn registry() -> &'static cmpth::DutyRegistry {
        &OWN
    }
}

pub struct Own;
cmpth::worker_tls_anchor!(Own);
cmpth::impl_with_defaults! {
    impl cmpth::UltConfig for Own {
        type Duties = OwnDuties;
    }
}

/// Two waiting duties wait at once: registered in a pool whose workers
/// are busy yielding, each run waits until the other has started: they are
/// tasks of the pool.  The pool shuts down only once they ended.
#[test]
fn waiting_duties_wait_at_once() {
    use cmpth::{SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
    type OD = <Own as DutySystem>::Duties;
    let ends = Arc::new(std::sync::Mutex::new(Vec::new()));
    let started = Arc::new(AtomicU32::new(0));
    let mk = move |ends: Arc<std::sync::Mutex<Vec<bool>>>| {
        let mut once = true;
        let started = Arc::clone(&started);
        duty_fn(move |_now| {
            if std::mem::take(&mut once) {
                let met = meet(&started, || Own::block_on(Own::sleep(Duration::from_millis(5))));
                ends.lock().unwrap().push(met);
            }
            None
        })
    };
    let e2 = Arc::clone(&ends);
    let (a, b) = Own::builder().workers(2).run(move || {
        let a = Own::register_sync_waiting(Some(<OD as DutyService>::Clock::now()), mk(Arc::clone(&e2)));
        let b = Own::register_sync_waiting(Some(<OD as DutyService>::Clock::now()), mk(Arc::clone(&e2)));
        let hs: Vec<_> = (0..2)
            .map(|_| {
                Own::spawn(move || {
                    let t = Instant::now();
                    while t.elapsed() < Duration::from_millis(10) {
                        Own::yield_now();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        (a, b)
    });
    // The pool waited for both runs.
    let ends = ends.lock().unwrap().clone();
    assert_eq!(ends.len(), 2, "the pool shut down before its duty tasks ended");
    assert!(ends.iter().all(|met| *met), "the waits ran one after the other");
    let (sa, sb) = (a.stats(), b.stats());
    drop(a);
    drop(b);
    eprintln!("{sa:?} {sb:?}");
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

static OWN2: cmpth::DutyRegistry = cmpth::DutyRegistry::new(cmpth::DutyOptions::DEFAULT);

pub struct Own2Duties;
impl cmpth::DutyDomain for Own2Duties {
    type Clock = cmpth::StdClock;
    fn registry() -> &'static cmpth::DutyRegistry {
        &OWN2
    }
}

pub struct Own2;
cmpth::worker_tls_anchor!(Own2);
cmpth::impl_with_defaults! {
    impl cmpth::UltConfig for Own2 {
        type Duties = Own2Duties;
    }
}

/// The pool's only worker computes and never yields: the keeper, in its
/// seat in the pool, starts the waiting duties' runs and resumes them, and
/// both wait at once.
#[test]
fn seated_keeper_runs_duty_tasks() {
    use cmpth::{StackfulBuilder, StackfulInitSystem};
    type OD = <Own2 as DutySystem>::Duties;
    let ends = Arc::new(std::sync::Mutex::new(Vec::new()));
    let started = Arc::new(AtomicU32::new(0));
    let mk = move |ends: Arc<std::sync::Mutex<Vec<(bool, std::thread::ThreadId)>>>| {
        let mut once = true;
        let started = Arc::clone(&started);
        duty_fn(move |_now| {
            if std::mem::take(&mut once) {
                let met = meet(&started, || Own2::block_on(Own2::sleep(Duration::from_millis(5))));
                ends.lock().unwrap().push((met, std::thread::current().id()));
            }
            None
        })
    };
    let e2 = Arc::clone(&ends);
    let (me, a, b) = Own2::builder().workers(1).run(move || {
        let me = std::thread::current().id();
        let t0 = Instant::now();
        let a = Own2::register_sync_waiting(Some(<OD as DutyService>::Clock::now()), mk(Arc::clone(&e2)));
        let b = Own2::register_sync_waiting(Some(<OD as DutyService>::Clock::now()), mk(Arc::clone(&e2)));
        while e2.lock().unwrap().len() < 2 {
            assert!(t0.elapsed() < 3 * MEET_LIMIT, "the duty tasks never ran");
            std::hint::spin_loop();
        }
        (me, a, b)
    });
    let ends = ends.lock().unwrap().clone();
    assert!(ends.iter().all(|x| x.0), "the waits ran one after the other");
    assert!(ends.iter().all(|x| x.1 != me), "a run resumed on the busy worker");
    assert_eq!(a.stats().keeper_polls + b.stats().keeper_polls, 2);
    drop(a);
    drop(b);
}
