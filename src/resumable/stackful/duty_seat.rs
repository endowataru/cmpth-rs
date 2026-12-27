//! A pool's duty tasks and the keeper's seat in it.
//!
//! A run of a waiting duty ([`SyncWaitingDuty`](crate::traits::SyncWaitingDuty))
//! starts as a task of the pool whose worker found it ready
//! ([`start_duty_task`]): pushed unstarted to the pool's duty queue, which
//! every worker takes from where it takes from the external queue, and
//! where the task goes back whenever it is woken.  So any worker of the
//! pool runs and resumes it.
//!
//! The pool has one more worker slot than it has workers: the keeper's
//! seat ([`Seat`]).  The duty service's keeper thread, offered the seat,
//! works there for the pool's lifetime: it runs the duties as before, and
//! the pool's duty tasks (once they waited its cost, for the workers to
//! take them first), never an ordinary task.  It never steals, and every
//! task it wakes goes to a queue, not to its own run queue.  It sits in
//! one pool at a time, the earliest offered; meanwhile the others' duty
//! tasks run on their workers alone.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::traits::component::duty::DutyJob;
use crate::resumable::common::desc::RunningTaskToken;
use crate::resumable::common::duty::{DutyRegistry, KeeperSeat, SeatRound};
use crate::resumable::common::external_queue::ExternalQueue;
use crate::resumable::common::scheduler::Scheduler;
use crate::resumable::common::system::{RunnableItem, WorkerSystem};
use crate::resumable::common::worker::{LocalQueue, UltWorker, WorkerOps};
use crate::resumable::stackful::desc::StackfulTaskDesc;
use crate::resumable::stackful::system::StackfulSchedulerSystem;
use crate::traits::common::TlsSlot;

const OFFERED: u8 = 0;
const SEATED: u8 = 1;
const CLOSING: u8 = 2;
const LEFT: u8 = 3;

/// The keeper's seat in a pool: the pool's last worker slot.
pub(crate) struct Seat<S: StackfulSchedulerSystem>
where
    S::Desc: StackfulTaskDesc,
{
    sched: Arc<Scheduler<S>>,
    state: AtomicU8,
}

impl<S> Seat<S>
where
    S: StackfulSchedulerSystem,
    S::Desc: StackfulTaskDesc,
{
    pub(crate) fn new(sched: Arc<Scheduler<S>>) -> Self {
        Seat { sched, state: AtomicU8::new(OFFERED) }
    }

    fn worker(&self) -> &UltWorker<S> {
        self.sched.workers.last().expect("a pool with a seat has its slot")
    }

    /// The pool shuts down: wait until the keeper left the seat (or never
    /// took it).
    pub(crate) fn close(self: &Arc<Self>, reg: &DutyRegistry) {
        if !reg.withdraw_seat(Arc::as_ptr(self) as *const ()) {
            if self.state.swap(CLOSING, Ordering::AcqRel) != LEFT {
                reg.wake_keeper();
                while self.state.load(Ordering::Acquire) != LEFT {
                    std::thread::yield_now();
                }
            }
        }
    }
}

impl<S> KeeperSeat for Seat<S>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    fn sit(&self, reg: &'static DutyRegistry) {
        if self.state.compare_exchange(OFFERED, SEATED, Ordering::AcqRel, Ordering::Acquire).is_err() {
            self.state.store(LEFT, Ordering::Release);
            return;
        }
        let wk = self.worker();
        S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
        // SAFETY: the slot's root descriptor, never tokenized before: the
        // keeper is the slot's only thread, and sits once.
        let root = unsafe { RunningTaskToken::from_raw(wk.root_desc() as *const S::Desc as *mut S::Desc) };
        wk.set_cur_task(root);
        while self.state.load(Ordering::Acquire) == SEATED {
            reg.keep_round(Some(self));
        }
        let _ = wk.take_cur_task();
        S::worker_tls().set(std::ptr::null_mut());
        self.state.store(LEFT, Ordering::Release);
    }
}

impl<S> SeatRound for Seat<S>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    fn tasks_ready_at(&self) -> u64 {
        self.sched.duty.ready_at.load(Ordering::Relaxed)
    }

    fn run_tasks(&self) {
        let wk = self.worker();
        self.sched.duty.ready_at.store(u64::MAX, Ordering::Relaxed);
        loop {
            // Its own run queue holds what its duty tasks pushed there
            // (a yield's defer); then the pool's duty queue.
            let next = match wk.try_pop() {
                Some(c) => c,
                None => match ExternalQueue::try_pop(&self.sched.duty.queue) {
                    Some(c) => c.into(),
                    None => break,
                },
            };
            next.run_on(wk);
        }
    }
}

/// [`StackfulInitSystem::start_duty_task`](crate::traits::StackfulInitSystem::start_duty_task)
/// on a pool of `S`.
pub(crate) fn start_duty_task<S>(job: DutyJob) -> Result<(), DutyJob>
where
    S: StackfulSchedulerSystem + WorkerSystem<Worker = UltWorker<S>>,
    S::Desc: StackfulTaskDesc,
{
    let Some(wk) = <UltWorker<S> as WorkerOps<S>>::current() else { return Err(job) };
    let sched = wk.shared();
    let duty = &sched.duty;
    if !duty.open.load(Ordering::Acquire) {
        return Err(job);
    }
    // Pairs with `close_duty_tasks`: either it sees the count, or we see
    // the pool closed.
    duty.live.fetch_add(1, Ordering::SeqCst);
    if !duty.open.load(Ordering::SeqCst) {
        duty.live.fetch_sub(1, Ordering::Release);
        return Err(job);
    }
    let p = SchedPtr(sched as *const Scheduler<S>);
    crate::resumable::stackful::thread::spawn_detached_into::<S, _>(
        move || {
            let p = p;
            job();
            // SAFETY: the pool shuts down only once this is 0.
            unsafe { &*p.0 }.duty.live.fetch_sub(1, Ordering::Release);
        },
        &duty.queue as *const S::ExternalQueue,
    );
    Ok(())
}

struct SchedPtr<S: WorkerSystem + crate::resumable::common::system::PoolSystem>(*const Scheduler<S>);
// SAFETY: the scheduler is `Sync`.
unsafe impl<S: WorkerSystem + crate::resumable::common::system::PoolSystem> Send for SchedPtr<S> {}

/// The pool shuts down: take no more duty tasks, and run those left
/// (here, on the calling task's worker too) until all ended.
pub(crate) fn close_duty_tasks<S>(sched: &Scheduler<S>)
where
    S: StackfulSchedulerSystem,
    S::Desc: StackfulTaskDesc,
    S::Worker: crate::resumable::stackful::worker::StackfulWorker<S>,
{
    use crate::resumable::stackful::worker::StackfulWorker;
    let duty = &sched.duty;
    duty.open.store(false, Ordering::SeqCst);
    while duty.live.load(Ordering::SeqCst) != 0 {
        let wk = S::Worker::current().expect("cmpth: pool closed outside its workers");
        if let Some(c) = ExternalQueue::try_pop(&duty.queue) {
            wk.push(c.into());
        }
        wk.yield_now();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use crate::resumable::common::worker::{UltWorker, WorkerOps};
    use crate::traits::system::stackful::{StackfulBuilder, StackfulInitSystem};
    use crate::DefaultDualTaskSystem;

    type S = DefaultDualTaskSystem;

    /// An idle worker takes a duty task from its loop: nothing else can,
    /// as this pool has no keeper and its other worker never suspends.
    #[test]
    fn idle_worker_takes_duty_tasks() {
        S::builder().workers(2).run(|| {
            let ran = Arc::new(AtomicBool::new(false));
            let ran2 = Arc::clone(&ran);
            let queue = &UltWorker::<S>::current().unwrap().shared().duty.queue as *const _;
            crate::resumable::stackful::thread::spawn_detached_into::<S, _>(
                move || ran2.store(true, Ordering::Release),
                queue,
            );
            let start = Instant::now();
            while !ran.load(Ordering::Acquire) {
                assert!(start.elapsed() < Duration::from_secs(20), "no idle worker took the duty task");
                std::thread::yield_now();
            }
        });
    }
}
