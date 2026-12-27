//! Background tasks proceed whatever the program's tasks do, without any
//! pool too, and work with the program's tasks: locks, wakes, joins.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use cmpth::traits::{StackfulMutex, StackfulSyncSystem, StacklessTaskSystem};
use cmpth::{
    BlockOnSystem, DefaultDualTaskSystem, DefaultStackfulOnlyTaskSystem, DefaultStacklessOnlyTaskSystem, JoinHandleLike, OsSystem,
    ParkDualTaskSystem, SpawnableStackfulTaskSystem, StackfulBackgroundSystem, StackfulBuilder, StackfulInitSystem, StacklessBackgroundSystem,
};

const US: fn(u64) -> Duration = Duration::from_micros;

/// (Exits: unwinding could wait for the very thing that hangs.)
fn until(what: &str, ok: impl Fn() -> bool) {
    let t = Instant::now();
    while !ok() {
        if t.elapsed() > Duration::from_secs(20) {
            eprintln!("STUCK: {what}");
            std::process::exit(101)
        }
        std::thread::sleep(US(100));
    }
}

/// A stackless yield, for any system (the generic one's future is not
/// known to be `Send`).
fn give_way() -> impl Future<Output = ()> + Send {
    let mut woken = false;
    std::future::poll_fn(move |cx| {
        if std::mem::replace(&mut woken, true) {
            return Poll::Ready(());
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    })
}

fn compute(stop: &AtomicBool) {
    while !stop.load(SeqCst) {
        std::hint::spin_loop()
    }
}

/// Runs `f` while a pool's 2 workers compute and never yield.
fn beside_computing_workers<S: StackfulInitSystem + SpawnableStackfulTaskSystem>(f: impl FnOnce()) {
    let (stop, up) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)));
    let (s2, u2) = (stop.clone(), up.clone());
    let t = std::thread::spawn(move || {
        S::builder().workers(2).run(move || {
            let (s3, u3) = (s2.clone(), u2.clone());
            let h = S::spawn(move || {
                u3.fetch_add(1, SeqCst);
                compute(&s3)
            });
            u2.fetch_add(1, SeqCst);
            compute(&s2);
            JoinHandleLike::join(h);
        })
    });
    until("workers up", || up.load(SeqCst) == 2);
    f();
    stop.store(true, SeqCst);
    t.join().unwrap();
}

/// Four parties, each waiting for the others in every round.
fn collective<S: StackfulBackgroundSystem>(rounds: u32) {
    let ep: Arc<Vec<AtomicU32>> = Arc::new((0..4).map(|_| AtomicU32::new(0)).collect());
    for me in 0..4 {
        let ep = ep.clone();
        drop(S::background(move || {
            for r in 1..=rounds {
                ep[me].store(r, SeqCst);
                while ep.iter().any(|e| e.load(SeqCst) < r) {
                    S::yield_now()
                }
            }
        }));
    }
    until("collective", || ep.iter().all(|e| e.load(SeqCst) == rounds));
}

fn proceeds<S: StackfulBackgroundSystem + StackfulInitSystem>() {
    collective::<S>(20);
    beside_computing_workers::<S>(|| collective::<S>(20));
}

#[test]
fn proceeds_parking() {
    proceeds::<ParkDualTaskSystem>()
}

/// Its idle workers spin for ever; the background worker sleeps.
#[test]
fn proceeds_spinning() {
    proceeds::<DefaultDualTaskSystem>()
}

#[test]
fn proceeds_stackful_only() {
    proceeds::<DefaultStackfulOnlyTaskSystem>()
}

#[test]
fn proceeds_on_os_threads() {
    collective::<OsSystem>(20)
}

fn stackless<S: StacklessBackgroundSystem>() {
    let n = Arc::new(AtomicU32::new(0));
    for _ in 0..4 {
        let n = n.clone();
        drop(<S as StacklessBackgroundSystem>::background(move || async move {
            let mut hs = vec![];
            for _ in 0..4 {
                let n = n.clone();
                hs.push(<S as StacklessTaskSystem>::spawn(move || async move {
                    for _ in 0..50 {
                        give_way().await;
                        n.fetch_add(1, SeqCst);
                    }
                }).await);
            }
            for h in hs {
                h.await;
            }
            n.fetch_add(1000, SeqCst);
        }));
    }
    until("stackless", || n.load(SeqCst) == 4 * 1200);
}

#[test]
fn stackless_tasks() {
    stackless::<DefaultStacklessOnlyTaskSystem>();
    beside_computing_workers::<ParkDualTaskSystem>(stackless::<ParkDualTaskSystem>);
}

/// Both sides take one lock, held across switches, and each waits for the
/// other's turn: every wake crosses between the two pools.
fn lock_hand_over<S>()
where
    S: StackfulBackgroundSystem + StackfulInitSystem + StackfulSyncSystem,
    S::Mutex<u32>: Send + Sync + 'static,
{
    let m: Arc<S::Mutex<u32>> = Arc::new(StackfulMutex::new(0));
    let take = |m: &S::Mutex<u32>, odd| loop {
        let mut g = m.lock();
        S::yield_now();
        if *g >= 400 {
            break;
        }
        if *g % 2 == odd {
            *g += 1
        }
        drop(g);
        S::yield_now()
    };
    let m2 = m.clone();
    let h = S::background(move || take(&m2, 1));
    S::builder().workers(2).run(move || {
        take(&m, 0);
        JoinHandleLike::join(h)
    });
}

#[test]
fn lock_hand_over_with_the_program() {
    lock_hand_over::<ParkDualTaskSystem>();
    lock_hand_over::<DefaultDualTaskSystem>();
}

/// The program's tasks join background tasks, finished and not, stackful
/// and stackless, and get their results and panics.
#[test]
fn join_from_the_program() {
    fn go<S>()
    where
        S: StackfulBackgroundSystem + StacklessBackgroundSystem + BlockOnSystem + StackfulInitSystem,
        <S as StacklessTaskSystem>::SpawnHandle<u64>: std::future::Future<Output = u64>,
    {
        S::builder().workers(3).run(|| {
            for i in 0..300u64 {
                let yields = i % 3 * 4;
                let f = <S as StackfulBackgroundSystem>::background(move || {
                    for _ in 0..yields {
                        <S as SpawnableStackfulTaskSystem>::yield_now()
                    }
                    vec![i; 3]
                });
                let l = <S as StacklessBackgroundSystem>::background(move || async move {
                    for _ in 0..yields {
                        give_way().await
                    }
                    i
                });
                assert_eq!(JoinHandleLike::join(f), vec![i; 3]);
                assert_eq!(S::block_on(l), i);
            }
            let bad = <S as StackfulBackgroundSystem>::background(|| -> u32 { panic!("a background task panics (expected)") });
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| JoinHandleLike::join(bad))).is_err());
        });
    }
    go::<ParkDualTaskSystem>();
    go::<DefaultDualTaskSystem>();
}

/// Tasks that keep waking each other do not hold up another.
#[test]
fn busy_background_tasks_share() {
    type S = ParkDualTaskSystem;
    let stop = Arc::new(AtomicBool::new(false));
    let hs: Vec<_> = (0..2)
        .map(|_| {
            let (s, done) = (stop.clone(), Arc::new(AtomicBool::new(false)));
            let d = done.clone();
            drop(<S as StackfulBackgroundSystem>::background(move || {
                while !s.load(SeqCst) {
                    <S as SpawnableStackfulTaskSystem>::yield_now()
                }
                d.store(true, SeqCst);
            }));
            done
        })
        .collect();
    collective::<S>(5);
    stop.store(true, SeqCst);
    until("busy tasks end", || hs.iter().all(|h| h.load(SeqCst)));
}

/// A stackful wait inside an async background task's poll suspends that
/// task, not the background worker.
#[test]
fn a_poll_that_waits() {
    type S = DefaultDualTaskSystem;
    let m = Arc::new(<S as StackfulSyncSystem>::Mutex::<u32>::new(0));
    let held = StackfulMutex::lock(&*m);
    let entered = Arc::new(AtomicU32::new(0));
    for _ in 0..3 {
        let (m, entered) = (m.clone(), entered.clone());
        drop(<S as StacklessBackgroundSystem>::background(move || async move {
            entered.fetch_add(1, SeqCst);
            *StackfulMutex::lock(&*m) += 1;
            <S as SpawnableStackfulTaskSystem>::spawn(move || *StackfulMutex::lock(&*m) += 10).join().unwrap();
            entered.fetch_add(10, SeqCst);
        }));
    }
    until("all three wait at once", || entered.load(SeqCst) == 3);
    drop(held);
    until("all three end", || entered.load(SeqCst) == 33);
    assert_eq!(*StackfulMutex::lock(&*m), 33);
}
