//! A waiting duty's run sleeps while a parked worker of another pool keeps
//! the duties' due times; that pool then ends.  The sleep must still end.
//! (When the keeper ran such a run in a one-worker pool of its own, it
//! parked there and slept through the wake meant for it.)  One test
//! function: the process-wide keeper must be free when it starts.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, BlockOnSystem, DutyClock, DutyService, DutySystem, ParkDualTaskSystem, StackfulBuilder, StackfulInitSystem, WaitingDutySystem};

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

#[test]
fn sleep_in_a_waiting_duty_outlives_the_timed_pool() {
    // Another pool: its one worker parks for 30 ms, keeping the due times.
    let other = std::thread::spawn(|| {
        Sys::builder().workers(1).run(|| Sys::block_on(Sys::sleep(Duration::from_millis(30))));
    });
    std::thread::sleep(Duration::from_millis(5));

    // The waiting duty's run sleeps past the other pool's end.
    let done = Arc::new(AtomicBool::new(false));
    let d2 = Arc::clone(&done);
    let waiting = Sys::register_sync_waiting(Some(<D as DutyService>::Clock::now()), duty_fn(move |_now| {
        Sys::block_on(Sys::sleep(Duration::from_millis(50)));
        d2.store(true, Ordering::Release);
        None
    }));
    other.join().unwrap();
    let t0 = Instant::now();
    while !done.load(Ordering::Acquire) {
        if t0.elapsed() > Duration::from_secs(3) {
            // A panic would hang instead: dropping the handle waits for the run.
            eprintln!("the waiting duty's sleep never ended");
            std::process::exit(101);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(waiting);
}
