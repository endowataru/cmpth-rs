//! Waiting duties' runs on the keeper: they go on whatever pools come and
//! go, on systems with and without tasks, and may be dropped from inside.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, BlockOnSystem, DutyClock, DutyHandleLike, DutyHandleOf, DutyRequesterLike, DutyService, DutySystem, OsSystem, ParkDualTaskSystem, StackfulBuilder, StackfulInitSystem, WaitingDutySystem};

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

fn now() -> Instant {
    <D as DutyService>::Clock::now()
}

/// Exits instead of panicking: unwinding would drop a handle, which waits
/// for the very run that hangs.
fn wait(what: &str, ok: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !ok() {
        if t0.elapsed() > Duration::from_secs(10) {
            // (Not `eprintln!`, which the test harness captures.)
            let _ = std::io::Write::write_all(&mut std::io::stderr(), format!("{what}: hung\n").as_bytes());
            std::process::exit(101);
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Short-lived pools, whose parked worker keeps the due times for the
/// keeper, come and go while a run sleeps again and again.
#[test]
fn run_outlives_other_pools() {
    let (done, n) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)));
    let (d2, n2) = (done.clone(), n.clone());
    let h = Sys::register_sync_waiting(Some(now()), duty_fn(move |_| {
        for _ in 0..200 {
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(400) {}
            Sys::block_on(Sys::sleep(Duration::from_millis(1)));
            n2.fetch_add(1, Ordering::Relaxed);
        }
        d2.store(true, Ordering::Release);
        None
    }));
    while !done.load(Ordering::Acquire) {
        std::thread::spawn(|| {
            Sys::builder().workers(1).run(|| {
                for _ in 0..12 {
                    Sys::block_on(Sys::sleep(Duration::from_micros(300)));
                }
            })
        })
        .join()
        .unwrap();
        // With no pool left, the run must go on.
        let before = n.load(Ordering::Relaxed);
        wait("run_outlives_other_pools", || done.load(Ordering::Acquire) || n.load(Ordering::Relaxed) != before);
    }
    drop(h);
}

/// `OsSystem` has no tasks: the run sleeps on a thread of its own, and the
/// keeper wakes it.
#[test]
fn os_system_sleeps() {
    let runs = Arc::new(AtomicU32::new(0));
    let r = runs.clone();
    let h = OsSystem::register_sync_waiting(Some(now()), duty_fn(move |t| {
        OsSystem::block_on(OsSystem::sleep(Duration::from_millis(5)));
        r.fetch_add(1, Ordering::Release);
        Some(t)
    }));
    wait("os_system_sleeps", || runs.load(Ordering::Acquire) >= 3);
    drop(h);
}

fn drops_itself<S: WaitingDutySystem<Duties = D> + BlockOnSystem>(what: &str)
where
    DutyHandleOf<S>: Send,
{
    let ok = Arc::new(AtomicBool::new(false));
    let slot: Arc<Mutex<Option<DutyHandleOf<S>>>> = Arc::new(Mutex::new(None));
    let (o, s) = (ok.clone(), slot.clone());
    let mut g = slot.lock().unwrap();
    *g = Some(S::register_sync_waiting(Some(now()), duty_fn(move |_| {
        S::block_on(S::sleep(Duration::from_millis(1)));
        let me = s.lock().unwrap().take();
        drop(me);
        S::block_on(S::sleep(Duration::from_millis(1)));
        o.store(true, Ordering::Release);
        None
    })));
    drop(g);
    wait(what, || ok.load(Ordering::Acquire));
}

#[test]
fn run_drops_itself() {
    drops_itself::<Sys>("run_drops_itself");
}

#[test]
fn os_run_drops_itself() {
    drops_itself::<OsSystem>("os_run_drops_itself");
}

/// A plain duty, on the keeper, drops a waiting one in the middle of its
/// run: the drop waits for the run, which only the keeper resumes.
#[test]
fn plain_run_drops_a_waiting_one() {
    for _ in 0..10 {
        let (started, ended, ok) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (s2, e2) = (started.clone(), ended.clone());
        let slot = Mutex::new(Some(Sys::register_sync_waiting(Some(now()), duty_fn(move |_| {
            s2.store(true, Ordering::Release);
            Sys::block_on(Sys::sleep(Duration::from_millis(5)));
            e2.store(true, Ordering::Release);
            None
        }))));
        wait("start", || started.load(Ordering::Acquire));
        let o = ok.clone();
        let plain = D::register(Some(now()), duty_fn(move |_| {
            let w = slot.lock().unwrap().take();
            drop(w);
            assert!(ended.load(Ordering::Acquire), "dropped before its run ended");
            o.store(true, Ordering::Release);
            None
        }));
        wait("plain_run_drops_a_waiting_one", || ok.load(Ordering::Acquire));
        drop(plain);
    }
}

/// A run of one system waits for the end of another system's run (it drops
/// that duty), while a third duty, of its own system, becomes ready.  In
/// parallel with the test above: neither may hold up the other.
#[test]
fn run_drops_another_systems() {
    use cmpth::DefaultDualTaskSystem as Other;
    for _ in 0..10 {
        let (started, ended) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (ok, third) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU32::new(0)));
        let (s2, e2) = (started.clone(), ended.clone());
        let slot = Mutex::new(Some(Other::register_sync_waiting(Some(now()), duty_fn(move |_| {
            s2.store(true, Ordering::Release);
            Other::block_on(Other::sleep(Duration::from_millis(5)));
            e2.store(true, Ordering::Release);
            None
        }))));
        wait("start", || started.load(Ordering::Acquire));
        let t2 = third.clone();
        let c = Sys::register_sync_waiting(None, duty_fn(move |_| {
            t2.fetch_add(1, Ordering::Release);
            None
        }));
        let r = c.requester();
        let (o, e) = (ok.clone(), ended.clone());
        let a = Sys::register_sync_waiting(Some(now()), duty_fn(move |_| {
            r.request(now() + Duration::from_millis(1));
            let other = slot.lock().unwrap().take();
            drop(other);
            // Still a task of its system.
            Sys::block_on(Sys::sleep(Duration::from_micros(100)));
            o.store(e.load(Ordering::Acquire), Ordering::Release);
            None
        }));
        wait("run_drops_another_systems", || ok.load(Ordering::Acquire) && third.load(Ordering::Acquire) == 1);
        drop((a, c));
    }
}
