//! A task's `yield_now` runs the ready duties: with every worker's tasks
//! waiting in `yield_now` loops (no worker ever idle) and a keeper that
//! would wait seconds, the duty they wait for still runs, on the workers.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use cmpth::{
    Duty, DutyBase, DutyDomain, DutyHandleLike, DutyOptions, DutyRegistry, DutyService, SpawnableStackfulTaskSystem,
    StackfulBuilder, StackfulInitSystem, StdClock,
};

static SLOW_KEEPER: DutyRegistry = DutyRegistry::new(DutyOptions {
    keeper_cost: Duration::from_secs(10),
    idle_cap: Duration::from_secs(10),
    ..DutyOptions::DEFAULT
});

pub struct SlowKeeperDuties;
impl DutyDomain for SlowKeeperDuties {
    type Clock = StdClock;
    fn registry() -> &'static DutyRegistry {
        &SLOW_KEEPER
    }
}

/// Sets the flag the tasks wait for; the tasks waiting count themselves
/// as blocked on it.
struct SetFlag {
    flag: Arc<AtomicBool>,
    blocked: AtomicU32,
}

impl DutyBase for SetFlag {
    type Time = Instant;
    const HAS_NUM_BLOCKED: bool = true;

    fn num_blocked(&self) -> u32 {
        self.blocked.load(Ordering::Relaxed)
    }
}

impl Duty for SetFlag {
    fn run(&self, _now: Instant) -> Option<Instant> {
        self.flag.store(true, Ordering::Relaxed);
        None
    }
}

/// Counts a waiting task as blocked on `d` while it lives.
struct Blocked<'a>(&'a SetFlag);

impl<'a> Blocked<'a> {
    fn new(d: &'a SetFlag) -> Self {
        d.blocked.fetch_add(1, Ordering::Relaxed);
        Blocked(d)
    }
}

/// A shared [`SetFlag`] as a duty.
struct SharedWork(Arc<SetFlag>);

impl DutyBase for SharedWork {
    type Time = Instant;
    const HAS_NUM_BLOCKED: bool = true;

    fn num_blocked(&self) -> u32 {
        self.0.num_blocked()
    }
}

impl Duty for SharedWork {
    fn run(&self, now: Instant) -> Option<Instant> {
        self.0.run(now)
    }
}

impl Drop for Blocked<'_> {
    fn drop(&mut self) {
        self.0.blocked.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct Sys;
cmpth::worker_tls_anchor!(Sys);
cmpth::impl_with_defaults! {
    impl cmpth::UltConfig for Sys {
        type Duties = SlowKeeperDuties;
    }
}

#[test]
fn yield_runs_ready_duties() {
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = Arc::clone(&flag);
    // Ready at once while a task waits.
    let work = Arc::new(SetFlag { flag: Arc::clone(&f2), blocked: AtomicU32::new(0) });
    let d = <SlowKeeperDuties as DutyService>::register(None, SharedWork(Arc::clone(&work)));
    let t0 = Instant::now();
    let d2 = Arc::clone(&work);
    Sys::builder().workers(2).run(move || {
        // Every task, the root included, first computes (so no worker is
        // idle when the waiters come), then waits in a yield loop: no join
        // waits, no idle loop, and the keeper waits seconds.
        let wait = move |flag: &AtomicBool, d: &SetFlag| {
            while t0.elapsed() < Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            let _w = Blocked::new(d);
            while !flag.load(Ordering::Relaxed) {
                Sys::yield_now();
                assert!(t0.elapsed() < Duration::from_secs(5), "the duty never ran");
            }
        };
        let hs: Vec<_> = (0..3)
            .map(|_| {
                let (flag, d) = (Arc::clone(&flag), Arc::clone(&d2));
                Sys::spawn(move || wait(&flag, &d))
            })
            .collect();
        wait(&flag, &d2);
        for h in hs {
            h.join().unwrap();
        }
    });
    assert!(t0.elapsed() >= Duration::from_millis(20));
    let st = d.stats();
    assert!(st.worker_polls > 0, "{st:?}");
    assert_eq!(st.keeper_polls, 0, "{st:?}");
}

/// A future that yields by waking itself once.
async fn wake_self() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await
}

/// The same with the waits written as `block_on` of a future that wakes
/// itself (a transport's polling wait): the wake during the poll is a
/// yield too.
#[test]
fn self_waking_block_on_runs_ready_duties() {
    use cmpth::BlockOnSystem;
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = Arc::clone(&flag);
    let work = Arc::new(SetFlag { flag: Arc::clone(&f2), blocked: AtomicU32::new(0) });
    let d = <SlowKeeperDuties as DutyService>::register(None, SharedWork(Arc::clone(&work)));
    let t0 = Instant::now();
    let d2 = Arc::clone(&work);
    Sys::builder().workers(2).run(move || {
        let wait = move |flag: &AtomicBool, d: &SetFlag| {
            while t0.elapsed() < Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            let _w = Blocked::new(d);
            Sys::block_on(async {
                while !flag.load(Ordering::Relaxed) {
                    wake_self().await;
                    assert!(t0.elapsed() < Duration::from_secs(5), "the duty never ran");
                }
            });
        };
        let hs: Vec<_> = (0..3)
            .map(|_| {
                let (flag, d) = (Arc::clone(&flag), Arc::clone(&d2));
                Sys::spawn(move || wait(&flag, &d))
            })
            .collect();
        wait(&flag, &d2);
        for h in hs {
            h.join().unwrap();
        }
    });
    let st = d.stats();
    assert!(st.worker_polls > 0, "{st:?}");
    assert_eq!(st.keeper_polls, 0, "{st:?}");
}
