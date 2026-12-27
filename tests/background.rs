//! Background tasks proceed whatever the program's tasks do, without any
//! pool too, and work with the program's tasks: locks, wakes, joins.  An
//! alarm tells them, and any other task, when to go on.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cmpth::traits::{StackfulMutex, StackfulSyncSystem, StacklessTaskSystem};
use cmpth::{
    duty_fn, AlarmLike, AlarmRingerLike, BlockOnSystem, DefaultDualTaskSystem, DefaultStackfulOnlyTaskSystem, DefaultStacklessOnlyTaskSystem,
    DutyClock, DutyService, DutySystem, DutyTimeOf, JoinHandleLike, OsSystem, ParkDualTaskSystem, SpawnableStackfulTaskSystem,
    StackfulBackgroundSystem, StackfulBuilder, StackfulInitSystem, StacklessBackgroundSystem,
};

fn now<S: DutySystem>() -> DutyTimeOf<S> {
    <<S::Duties as DutyService>::Clock as DutyClock>::now()
}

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
fn collective<S: StackfulBackgroundSystem + BlockOnSystem + DutySystem>(rounds: u32) {
    let ep: Arc<Vec<AtomicU32>> = Arc::new((0..4).map(|_| AtomicU32::new(0)).collect());
    for me in 0..4 {
        let ep = ep.clone();
        drop(S::background(move || {
            for r in 1..=rounds {
                ep[me].store(r, SeqCst);
                while ep.iter().any(|e| e.load(SeqCst) < r) {
                    S::block_on(S::sleep(US(100)))
                }
            }
        }));
    }
    until("collective", || ep.iter().all(|e| e.load(SeqCst) == rounds));
}

fn proceeds<S: StackfulBackgroundSystem + BlockOnSystem + DutySystem + StackfulInitSystem>() {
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

fn stackless<S: StacklessBackgroundSystem + DutySystem>() {
    let n = Arc::new(AtomicU32::new(0));
    for _ in 0..4 {
        let n = n.clone();
        drop(<S as StacklessBackgroundSystem>::background(move || async move {
            let mut hs = vec![];
            for _ in 0..4 {
                let n = n.clone();
                hs.push(<S as StacklessTaskSystem>::spawn(move || async move {
                    let mut a = S::alarm();
                    for _ in 0..50 {
                        a.wait(Some(now::<S>() + US(100))).await;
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

/// A duty looks and rings; the task it rings takes a lock that a task of
/// the program holds across a wait.
fn lock_hand_over<S>()
where
    S: StackfulBackgroundSystem + BlockOnSystem + DutySystem + StackfulInitSystem + StackfulSyncSystem,
    S::Mutex<u32>: Send + Sync + 'static,
{
    let m: Arc<S::Mutex<u32>> = Arc::new(StackfulMutex::new(0));
    let (asked, given) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    let mut alarm = S::alarm();
    let ringer = alarm.ringer();
    let (m2, a, g) = (m.clone(), asked.clone(), given.clone());
    drop(S::background(move || {
        while g.load(SeqCst) < 200 {
            S::block_on(alarm.wait(None));
            while a.swap(0, SeqCst) != 0 {
                *m2.lock() += 1;
                g.fetch_add(1, SeqCst);
            }
        }
    }));
    let a = asked.clone();
    let look = <S as DutySystem>::Duties::register(Some(now::<S>()), duty_fn(move |t| {
        if a.load(SeqCst) != 0 {
            ringer.ring()
        }
        Some(t + US(10))
    }));
    S::builder().workers(2).run(move || {
        for i in 1..=200 {
            let g = m.lock();
            asked.store(1, SeqCst);
            S::block_on(S::sleep(US(50)));
            assert_eq!(*g, i - 1);
            drop(g);
            while given.load(SeqCst) < i {
                S::yield_now()
            }
        }
    });
    drop(look);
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
        S: StackfulBackgroundSystem + StacklessBackgroundSystem + BlockOnSystem + DutySystem + StackfulInitSystem,
        <S as StacklessTaskSystem>::SpawnHandle<u64>: std::future::Future<Output = u64>,
    {
        S::builder().workers(3).run(|| {
            for i in 0..300u64 {
                let wait = US(i % 3 * 40);
                let f = <S as StackfulBackgroundSystem>::background(move || {
                    if !wait.is_zero() {
                        S::block_on(S::sleep(wait));
                    }
                    vec![i; 3]
                });
                let l = <S as StacklessBackgroundSystem>::background(move || async move {
                    if !wait.is_zero() {
                        S::sleep(wait).await;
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

/// Tasks that keep waking each other do not hold up the duties, nor
/// another task.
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
    let n = Arc::new(AtomicU32::new(0));
    let n2 = n.clone();
    let duty = <S as DutySystem>::Duties::register(Some(now::<S>()), duty_fn(move |t| {
        n2.fetch_add(1, SeqCst);
        Some(t + US(100))
    }));
    until("duty beside busy background tasks", || n.load(SeqCst) >= 100);
    collective::<S>(5);
    stop.store(true, SeqCst);
    until("busy tasks end", || hs.iter().all(|h| h.load(SeqCst)));
    drop(duty);
}

/// A ring ends a wait, at once and once; one that comes first is kept; a
/// time alone never comes early; a wait given up leaves nothing behind.
#[test]
fn alarm() {
    type S = ParkDualTaskSystem;
    S::builder().workers(2).run(|| {
        let mut a = S::alarm();
        let r = a.ringer();
        r.ring();
        r.ring();
        S::block_on(a.wait(None));
        let far = || Some(now::<S>() + Duration::from_secs(3600));
        for d in [300, 100, 200, 50, 400] {
            let t = Instant::now();
            S::block_on(a.wait(Some(now::<S>() + US(d))));
            assert!(t.elapsed() >= US(d), "early");
        }
        // Given up after one poll: neither its time nor its waker counts.
        {
            let mut w = std::pin::pin!(a.wait(Some(now::<S>() + US(100))));
            assert!(w.as_mut().poll(&mut std::task::Context::from_waker(std::task::Waker::noop())).is_pending());
        }
        let t = Instant::now();
        let r2 = r.clone();
        let h = <S as SpawnableStackfulTaskSystem>::spawn(move || {
            S::block_on(S::sleep(Duration::from_millis(20)));
            r2.ring();
        });
        S::block_on(a.wait(far()));
        assert!(t.elapsed() >= Duration::from_millis(20), "ended by a wait given up");
        JoinHandleLike::join(h);
        // Earlier than an entry left behind, and later.
        let t = Instant::now();
        S::block_on(a.wait(Some(now::<S>() + US(500))));
        assert!(t.elapsed() >= US(500) && t.elapsed() < Duration::from_secs(5));
    });
}

/// Rings from many threads, against waits with times: none is lost.
#[test]
fn rings_race_with_waits() {
    type S = ParkDualTaskSystem;
    let mut a = S::alarm();
    let r = a.ringer();
    let (sent, seen) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    let (s2, e2) = (sent.clone(), seen.clone());
    const N: u32 = 3 * 3000;
    drop(<S as StackfulBackgroundSystem>::background(move || {
        let mut i = 0;
        while e2.load(SeqCst) < N {
            i += 1;
            // Half without a time: only a ring gets it on.
            S::block_on(a.wait((i % 2 == 0).then(|| now::<S>() + US(i % 7 * 10))));
            e2.store(s2.load(SeqCst), SeqCst);
        }
    }));
    let gate = Mutex::new(());
    std::thread::scope(|sc| {
        for k in 0..3 {
            let (sent, seen, r, gate) = (&sent, &seen, r.clone(), &gate);
            sc.spawn(move || {
                for i in 0..3000 {
                    let mine = sent.fetch_add(1, SeqCst) + 1;
                    r.ring();
                    if i % (k + 2) == 0 {
                        let _g = gate.lock();
                        until("a ring", || seen.load(SeqCst) >= mine);
                    }
                }
            });
        }
    });
    until("the last ring", || seen.load(SeqCst) == N);
}

/// A loop keeps its period, answers a ring, does not starve others while it
/// is always due, and its drop waits for a run that waits and for the body.
#[test]
fn background_loop() {
    use cmpth::BackgroundLoop;
    type S = cmpth::ParkDualTaskSystem;
    let (runs, in_run) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    let (r, i) = (Arc::clone(&runs), Arc::clone(&in_run));
    let held = Arc::new(());
    let h = Arc::clone(&held);
    let rung = BackgroundLoop::<S>::start(None, move |_| {
        let _ = &h;
        i.store(1, SeqCst);
        S::block_on(S::sleep(Duration::from_millis(2)));
        i.store(0, SeqCst);
        r.fetch_add(1, SeqCst);
        None
    });
    let busy = BackgroundLoop::<S>::start(None, |now| Some(now));
    busy.ring();
    for n in 1..=20 {
        rung.ring();
        let t = Instant::now();
        while runs.load(SeqCst) < n {
            assert!(t.elapsed() < Duration::from_secs(10), "not run after a ring");
            std::thread::yield_now();
        }
    }
    rung.ring();
    while in_run.load(SeqCst) == 0 {
        std::thread::yield_now();
    }
    drop(rung);
    assert_eq!(in_run.load(SeqCst), 0);
    assert_eq!(Arc::strong_count(&held), 1);
    drop(busy);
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

/// Runs `f` while a pool's 3 workers have nothing to do, then ends the pool.
fn beside_idle_workers<S: StackfulInitSystem + BlockOnSystem + DutySystem>(f: impl FnOnce() + Send + 'static) {
    let done = Arc::new(AtomicBool::new(false));
    let d = done.clone();
    let t = std::thread::spawn(move || {
        f();
        d.store(true, SeqCst)
    });
    S::builder().workers(3).run(move || {
        while !done.load(SeqCst) {
            S::block_on(S::sleep(US(200)))
        }
    });
    t.join().unwrap();
}

/// Idle workers run background tasks as well, and what those tasks do
/// (suspend, yield, spawn, wait in a poll) stays among background tasks.
#[test]
fn idle_workers_help() {
    type S = DefaultDualTaskSystem;
    let (own, others) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
    let (o, h) = (own.clone(), others.clone());
    beside_idle_workers::<S>(move || {
        let t = Instant::now();
        while h.load(SeqCst) == 0 || t.elapsed() < Duration::from_millis(50) {
            if t.elapsed() > Duration::from_secs(20) {
                eprintln!("STUCK: no idle worker ran a background task");
                std::process::exit(101)
            }
            let left = Arc::new(AtomicU32::new(8));
            for _ in 0..8 {
                let (o, h, left) = (o.clone(), h.clone(), left.clone());
                drop(<S as StackfulBackgroundSystem>::background(move || {
                    for _ in 0..20 {
                        let at_home = std::thread::current().name() == Some("cmpth-background");
                        (if at_home { &o } else { &h }).fetch_add(1, SeqCst);
                        S::block_on(S::sleep(US(20)));
                        <S as SpawnableStackfulTaskSystem>::yield_now();
                        JoinHandleLike::join(<S as SpawnableStackfulTaskSystem>::spawn(<S as SpawnableStackfulTaskSystem>::yield_now));
                    }
                    left.fetch_sub(1, SeqCst);
                }));
            }
            until("tasks beside idle workers", || left.load(SeqCst) == 0);
        }
    });
    println!("turns on the background thread {}, on idle workers {}", own.load(SeqCst), others.load(SeqCst));
}

#[test]
fn everything_beside_idle_workers() {
    beside_idle_workers::<DefaultDualTaskSystem>(|| {
        for _ in 0..20 {
            a_poll_that_waits();
        }
        collective::<DefaultDualTaskSystem>(200)
    });
    beside_idle_workers::<ParkDualTaskSystem>(|| {
        stackless::<ParkDualTaskSystem>();
        collective::<ParkDualTaskSystem>(200)
    });
    beside_idle_workers::<DefaultStackfulOnlyTaskSystem>(|| collective::<DefaultStackfulOnlyTaskSystem>(200));
}
