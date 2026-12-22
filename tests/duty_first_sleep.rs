//! The process's first `sleep` inside an [`cmpth::AsyncWaitingDuty`]'s run
//! (its own test binary, so that nothing slept before): the run's segments
//! run under the registry's lock, and registering the timers' duty there
//! took that lock again and hung.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cmpth::{AsyncWaitingDuty, DutyBase, DutyClock, DutyService, DutySystem, ParkDualTaskSystem};

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

#[test]
fn first_sleep_in_an_async_waiting_duty() {
    struct Once(Arc<AtomicBool>);
    impl DutyBase for Once {
        type Time = Instant;
    }
    impl AsyncWaitingDuty for Once {
        fn run(self: Arc<Self>, _now: Instant) -> impl std::future::Future<Output = Option<Instant>> + Send + 'static {
            async move {
                Sys::sleep(Duration::from_millis(1)).await;
                self.0.store(true, Ordering::Relaxed);
                None
            }
        }
    }
    let done = Arc::new(AtomicBool::new(false));
    let _h = D::register_async_waiting(Some(<D as DutyService>::Clock::now()), Once(Arc::clone(&done)));
    let t0 = Instant::now();
    while !done.load(Ordering::Relaxed) {
        assert!(t0.elapsed() < Duration::from_secs(10), "the async run never finished");
        std::thread::sleep(Duration::from_millis(1));
    }
}
