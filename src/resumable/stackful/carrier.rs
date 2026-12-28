//! Passing a worker from one base thread to another.
//!
//! A worker is a queue and a scheduler loop.  The loop runs on a pooled
//! stack ([`loop_stack`](super::loop_stack)), so any base thread can run it;
//! what belongs to the thread is only the stack it started with.  That and
//! the word it sleeps on are its [`Carrier`].
//!
//! A task that must keep its base thread for a while, because it is about to
//! block it or is halfway through code that knows threads by their identity
//! (a lock of the C library, say), gives its worker to another thread
//! ([`step_aside`]): a spare one, or a new one.  The task then has the thread
//! for itself, without a worker.  To go on as a task it needs one again; a
//! small task ([`giver`]) that the pool runs like any other hands over the
//! worker it runs on, and the thread it leaves becomes the next spare.
//!
//! A thread belongs to the pool that made it, which cannot finish without it.
//! An idle worker may play the background pool's worker for a turn, so a task
//! that keeps its thread then may get it back with a worker of another pool;
//! that worker goes home ([`go_home`]) once its loop runs again.
//!
//! All of it is behind [`SwitchingThreads`]; with
//! [`FixedThreads`](crate::FixedThreads) none of it is there.
//!
//! This is what Shiina et al. (PPoPP 2021) call KLT-switching, used where a
//! task asks for it rather than on a timer.

use std::cell::Cell;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use crate::os::OsSystem;
use crate::resumable::common::desc::{HasExternalQueue, RunningTaskToken, SuspendedTaskToken, TaskDescAlloc, TaskDescCore};
use crate::resumable::common::duty::{DutyRegistry, PoolId};
use crate::resumable::common::idle::futex;
use crate::resumable::common::pool::{free_desc, Node};
use crate::resumable::common::scheduler::{worker_idle_loop, Scheduler};
use crate::resumable::common::stack::StackAlloc;
use crate::resumable::common::system::{PoolSystem, WorkerSystem};
use crate::resumable::common::thread::align_down;
use crate::resumable::common::threads::ThreadPolicy;
use crate::resumable::common::worker::{LocalQueue, TaskPool, UltWorker, WorkerOps};
use crate::resumable::stackful::desc::{HasCtx, StackfulTaskDesc};
use crate::resumable::stackful::loop_stack::{start_loop, thread_desc, LoopPlan};
use crate::resumable::stackful::system::StackfulSchedulerSystem;
use crate::resumable::stackful::worker::{ContextSwitcher, StackfulLocalQueue, StackfulWorker};
use crate::spin::SpinLock;
use crate::traits::common::TlsSlot;
use crate::traits::stackful::{ContextPolicy, JoinHandleLike, SpawnableStackfulTaskSystem, Transfer};

/// Workers can change their base threads: a task can keep its own
/// ([`StackfulBlockingSystem`](crate::StackfulBlockingSystem)) while another
/// thread goes on with the worker.
pub struct SwitchingThreads;

/// A [`ThreadPolicy`] with which a task can keep its base thread; see
/// [`StackfulBlockingSystem`](crate::StackfulBlockingSystem).
pub trait KeepThread<S: WorkerSystem + PoolSystem>: ThreadPolicy<S> {
    /// [`StackfulBlockingSystem::blocking`](crate::StackfulBlockingSystem::blocking).
    fn blocking<R>(f: impl FnOnce() -> R) -> R;
    /// [`StackfulBlockingSystem::elsewhere`](crate::StackfulBlockingSystem::elsewhere).
    fn elsewhere<R: Send>(f: impl FnOnce() -> R + Send) -> R;
}

/// The systems it is for.
pub trait Switching:
    StackfulSchedulerSystem
    + WorkerSystem<Worker = UltWorker<Self>, Base = OsSystem>
    + PoolSystem<Threads = SwitchingThreads, Desc: StackfulTaskDesc>
{
}
impl<S> Switching for S where
    S: StackfulSchedulerSystem
        + WorkerSystem<Worker = UltWorker<S>, Base = OsSystem>
        + PoolSystem<Threads = SwitchingThreads, Desc: StackfulTaskDesc>
{
}

/// What [`SwitchingThreads`] keeps per worker.
pub struct Local<S: WorkerSystem + PoolSystem> {
    /// The base thread that runs the worker; null if it cannot be passed on.
    carrier: Cell<*const Carrier<S>>,
    /// What the next thread that gets the worker goes on with, if not the
    /// loop.
    first: Cell<Option<SuspendedTaskToken<S::Desc>>>,
    /// The background pool's worker: the idle worker that plays it on its
    /// own thread; null if none does.
    host: Cell<*const UltWorker<S>>,
    /// Likewise: how many of its tasks wait to run in its own loop...
    want_own: Cell<usize>,
    /// ... which has the next turn therefore.
    reserved: AtomicBool,
}

impl<S: WorkerSystem + PoolSystem> Default for Local<S> {
    fn default() -> Self {
        Local {
            carrier: Cell::new(ptr::null()),
            first: Cell::new(None),
            host: Cell::new(ptr::null()),
            want_own: Cell::new(0),
            reserved: AtomicBool::new(false),
        }
    }
}

impl<S: Switching> ThreadPolicy<S> for SwitchingThreads {
    type Shared = Carriers<S>;
    type Local = Local<S>;

    fn start(wk: &UltWorker<S>) {
        let shared = wk.shared();
        wk.threads.carrier.set(shared.threads.add(true, shared));
        add_spares(shared, S::SPARE_THREADS);
    }

    fn finish(wk: &UltWorker<S>) {
        finish_on_main(wk);
    }

    fn run_worker(wk: &UltWorker<S>) {
        loop_on_thread(wk, LoopPlan { body: worker_idle_loop::<S>, end: Box::new(base_of::<S>) });
    }

    fn run_for_ever(wk: &UltWorker<S>, body: fn(&UltWorker<S>)) -> ! {
        let end = Box::new(|_: &UltWorker<S>| -> SuspendedTaskToken<S::Desc> { unreachable!("cmpth: a loop for ever ended") });
        loop_on_thread(wk, LoopPlan { body, end });
        unreachable!("cmpth: a pool for ever finished")
    }

    fn run_idle(duties: &DutyRegistry, by: PoolId) {
        duties.run_idle_by(by);
    }

    fn play(wk: &UltWorker<S>, host: Option<&UltWorker<S>>, by: PoolId, turn: impl FnOnce()) {
        // Only if it is the one that calls: else the stack below is also
        // that of a worker of another system, which cannot change its thread.
        let host = host.filter(|h| ptr::eq(&h.shared().pool.finished, by));
        // That of the pool's own thread, whose loop sleeps meanwhile.
        let own = wk.threads.carrier.replace(host.map_or(ptr::null(), |h| h.threads.carrier.get()));
        wk.threads.host.set(host.map_or(ptr::null(), |h| h as *const _));
        turn();
        wk.threads.host.set(ptr::null());
        wk.threads.carrier.set(own);
        // The turn may have ended on another thread, and the host with it.
        if let Some(h) = host {
            go_home(h);
        }
    }

    fn settle(wk: &UltWorker<S>) {
        go_home(wk);
    }

    fn reserve_turn(wk: &UltWorker<S>) -> bool {
        let r = wk.threads.want_own.get() != 0;
        if r {
            wk.threads.reserved.store(true, Ordering::Release);
        }
        r
    }

    fn take_reserved(wk: &UltWorker<S>) -> bool {
        wk.threads.reserved.swap(false, Ordering::Acquire)
    }
}

impl<S: Switching> KeepThread<S> for SwitchingThreads {
    fn blocking<R>(f: impl FnOnce() -> R) -> R {
        blocking::<S, R>(f)
    }

    fn elsewhere<R: Send>(f: impl FnOnce() -> R + Send) -> R {
        elsewhere::<S, R, _>(f)
    }
}

/// Run `plan` for `wk` on the calling thread, and, once `wk` has left the
/// thread, any other worker the thread is given.
fn loop_on_thread<S: Switching>(wk: &UltWorker<S>, plan: LoopPlan<S>) {
    let shared = wk.shared();
    // SAFETY: see `Carriers`.
    let c = unsafe { &*shared.threads.add(false, shared) };
    let thread = Box::new(thread_desc::<S>(shared));
    enter(c, wk);
    // SAFETY: just made; `thread` outlives the token.
    wk.set_cur_task(unsafe { RunningTaskToken::from_raw(&*thread as *const S::Desc as *mut S::Desc) });
    let wk = start_loop(wk, plan, |_, prev| {
        c.desc.set(prev.desc());
        c.base.set(Some(prev));
    });
    if back(c, wk) {
        serve(c);
    }
}

/// A base thread of a pool, apart from the worker it runs.
pub struct Carrier<S: WorkerSystem + PoolSystem> {
    /// The thread's own stack while a worker's loop or task runs on it.
    base: Cell<Option<SuspendedTaskToken<S::Desc>>>,
    /// Its descriptor.
    desc: Cell<*mut S::Desc>,
    /// Set by whoever goes back to `base`: who gets the worker; null if its
    /// loop has ended.
    heir: Cell<*const Carrier<S>>,
    /// Likewise, if the worker's loop has ended: the starting thread.
    ending: Cell<*const Carrier<S>>,
    /// The worker to run next, null if none.
    granted: AtomicPtr<UltWorker<S>>,
    /// The starting thread's: its worker, whose loop has ended.  Apart from
    /// `granted`, as the thread may still have another worker to run first.
    ended: AtomicPtr<UltWorker<S>>,
    /// Nothing will be granted any more.
    retired: AtomicBool,
    /// Bumped after each change of these.
    signal: AtomicU32,
    /// The thread that started the pool: it outlives the workers' loops.
    main: bool,
    /// The pool it belongs to.
    home: *const Scheduler<S>,
}

// SAFETY: the cells are the thread's own.
unsafe impl<S: WorkerSystem + PoolSystem> Send for Carrier<S> {}
unsafe impl<S: WorkerSystem + PoolSystem> Sync for Carrier<S> {}

impl<S: Switching> Carrier<S> {
    fn home(&self) -> &Scheduler<S> {
        // SAFETY: a pool joins its threads before it goes away.
        unsafe { &*self.home }
    }

    fn grant(&self, wk: &UltWorker<S>) {
        let old = self.granted.swap(wk as *const _ as *mut _, Ordering::AcqRel);
        assert!(old.is_null(), "cmpth: a thread got two workers");
        self.notify();
    }

    fn notify(&self) {
        self.signal.fetch_add(1, Ordering::Release);
        futex::wake(&self.signal, false);
    }

    fn retire(&self) {
        self.retired.store(true, Ordering::Release);
        self.notify();
    }

    /// Sleep until `look` finds something.
    fn sleep_until<T>(&self, mut look: impl FnMut() -> Option<T>) -> T {
        loop {
            let seen = self.signal.load(Ordering::Acquire);
            if let Some(t) = look() {
                return t;
            }
            futex::wait(&self.signal, seen);
        }
    }

    fn take(from: &AtomicPtr<UltWorker<S>>) -> Option<&UltWorker<S>> {
        // SAFETY: a worker of a pool that waits for this thread.
        unsafe { from.swap(ptr::null_mut(), Ordering::AcqRel).as_ref() }
    }

    /// From a task that keeps the thread: sleep until a worker is granted.
    /// (Not `ended`: that is for the thread's own stack, later.)
    fn wait_granted(&self) -> &UltWorker<S> {
        self.sleep_until(|| Self::take(&self.granted))
    }

    /// From the thread's own stack: the next worker to run; `None`: retired.
    fn next(&self) -> Option<&UltWorker<S>> {
        self.sleep_until(|| {
            if let Some(wk) = Self::take(&self.granted) {
                return Some(Some(wk));
            }
            // Only once no one can take this thread for a spare one: if
            // someone has, a grant is on its way.
            if !self.ended.load(Ordering::Acquire).is_null() && self.home().threads.withdraw(self) {
                return Some(Self::take(&self.ended));
            }
            self.retired.load(Ordering::Acquire).then_some(None)
        })
    }
}

type BaseHandle<S> = <<S as WorkerSystem>::Base as SpawnableStackfulTaskSystem>::JoinHandle<()>;

/// The base threads of a pool.
pub struct Carriers<S: WorkerSystem + PoolSystem> {
    /// Without a worker, asleep or about to be: every thread that is on its
    /// own stack, until taken.
    spare: SpinLock<Spare<S>>,
    /// Every carrier, kept for as long as the pool: a grant may still touch
    /// one whose thread has gone on.
    #[allow(clippy::vec_box)]
    all: SpinLock<Vec<Box<Carrier<S>>>>,
    /// The threads made here.
    made: SpinLock<Vec<BaseHandle<S>>>,
    /// The one that started the pool; set before the others run.
    main: Cell<*const Carrier<S>>,
    /// How many workers' loops have ended.
    ended: AtomicU32,
}

struct Spare<S: WorkerSystem + PoolSystem> {
    list: Vec<*const Carrier<S>>,
    retired: bool,
}

// SAFETY: the pointers are into `all`.
unsafe impl<S: WorkerSystem + PoolSystem> Send for Carriers<S> {}
unsafe impl<S: WorkerSystem + PoolSystem> Sync for Carriers<S> {}

impl<S: WorkerSystem + PoolSystem> Default for Carriers<S> {
    fn default() -> Self {
        Carriers {
            spare: SpinLock::new(Spare { list: Vec::new(), retired: false }),
            all: SpinLock::new(Vec::new()),
            made: SpinLock::new(Vec::new()),
            main: Cell::new(ptr::null()),
            ended: AtomicU32::new(0),
        }
    }
}

impl<S: Switching> Carriers<S> {
    fn add(&self, main: bool, home: &Scheduler<S>) -> *const Carrier<S> {
        let c = Box::new(Carrier {
            base: Cell::new(None),
            desc: Cell::new(ptr::null_mut()),
            heir: Cell::new(ptr::null()),
            ending: Cell::new(ptr::null()),
            granted: AtomicPtr::default(),
            ended: AtomicPtr::default(),
            retired: AtomicBool::new(false),
            signal: AtomicU32::new(0),
            main,
            home,
        });
        let p = &*c as *const Carrier<S>;
        self.all.lock().push(c);
        if main {
            self.main.set(p);
        }
        p
    }

    fn put(&self, c: &Carrier<S>) {
        let mut s = self.spare.lock();
        if !s.retired {
            s.list.push(c);
        } else if !c.main {
            drop(s);
            c.retire();
        }
    }

    /// No longer a spare one; false if it was taken.
    fn withdraw(&self, c: &Carrier<S>) -> bool {
        let list = &mut self.spare.lock().list;
        let i = list.iter().position(|x| ptr::eq(*x, c));
        i.map(|i| list.swap_remove(i)).is_some()
    }

    fn loop_ended(&self) {
        self.ended.fetch_add(1, Ordering::Release);
        futex::wake(&self.ended, false);
    }

    /// Sleep until `n` workers' loops have ended.
    fn wait_ended(&self, n: usize) {
        loop {
            let seen = self.ended.load(Ordering::Acquire);
            if seen as usize >= n {
                return;
            }
            futex::wait(&self.ended, seen);
        }
    }

    /// The pool has finished: every spare thread returns.
    fn retire(&self) {
        let list = {
            let mut s = self.spare.lock();
            s.retired = true;
            std::mem::take(&mut s.list)
        };
        for c in list {
            // SAFETY: see `Carriers`.
            let c = unsafe { &*c };
            if !c.main {
                c.retire();
            }
        }
    }
}

/// A thread for a worker: a spare one, or a new one.
fn take_spare<S: Switching>(shared: &Scheduler<S>) -> &Carrier<S> {
    let c = shared.threads.spare.lock().list.pop();
    // SAFETY: see `Carriers`.
    unsafe { &*c.unwrap_or_else(|| add_thread(shared)) }
}

/// Start `n` spare threads ahead of need.
fn add_spares<S: Switching>(shared: &Scheduler<S>, n: usize) {
    for _ in 0..n {
        let c = add_thread(shared);
        // SAFETY: see `Carriers`.
        shared.threads.put(unsafe { &*c });
    }
}

fn add_thread<S: Switching>(shared: &Scheduler<S>) -> *const Carrier<S> {
    struct Ptrs<S: WorkerSystem + PoolSystem>(*const Scheduler<S>, *const Carrier<S>);
    // SAFETY: both are `Sync`.
    unsafe impl<S: WorkerSystem + PoolSystem> Send for Ptrs<S> {}
    let c = shared.threads.add(false, shared);
    let p = Ptrs(shared, c);
    let h = S::Base::spawn(move || {
        let p = p;
        // SAFETY: the pool joins this thread before it goes away.
        let (shared, c) = unsafe { (&*p.0, &*p.1) };
        let desc = Box::new(thread_desc::<S>(shared));
        c.desc.set(&*desc as *const S::Desc as *mut S::Desc);
        serve(c);
    });
    shared.threads.made.lock().push(h);
    c
}

/// Let the calling thread, `c`, run `wk`.
fn enter<S: Switching>(c: &Carrier<S>, wk: &UltWorker<S>) {
    S::worker_tls().set(wk as *const UltWorker<S> as *mut UltWorker<S>);
    wk.threads.carrier.set(c);
    let own = program_worker(wk);
    own.threads.carrier.set(c);
    if !own.background {
        let shared = own.shared();
        own.hooks_slot().start(&shared.pool.hooks, own.num(), shared.workers.len());
    }
}

/// The worker whose pool the thread that runs `wk` should be of: the idle
/// one that plays `wk`, if any.
fn program_worker<S: Switching>(wk: &UltWorker<S>) -> &UltWorker<S> {
    // SAFETY: its loop waits for `wk`'s turn to end.
    unsafe { wk.threads.host.get().as_ref() }.unwrap_or(wk)
}

/// The reverse of [`enter`].
fn leave<S: Switching>(wk: &UltWorker<S>) {
    let own = program_worker(wk);
    own.hooks_slot().stop(&own.shared().pool.hooks);
    own.threads.carrier.set(ptr::null());
    wk.threads.carrier.set(ptr::null());
    S::worker_tls().set(ptr::null_mut());
}

/// Run whatever workers `c` is granted, on its thread's own stack.
fn serve<S: Switching>(c: &Carrier<S>) {
    while let Some(wk) = c.next() {
        enter(c, wk);
        // SAFETY: this thread's descriptor, in no token while it waited.
        wk.set_cur_task(unsafe { RunningTaskToken::from_raw(c.desc.get()) });
        let next = wk.threads.first.take().unwrap_or_else(|| wk.take_root_cont());
        let wk = wk.suspend_to_cont(next, |_, prev| c.base.set(Some(prev)));
        if !back(c, wk) {
            return;
        }
    }
}

/// `c`'s own stack goes on, with `wk` still on its thread: pass `wk` on.
/// Whether to wait for another one.
fn back<S: Switching>(c: &Carrier<S>, wk: &UltWorker<S>) -> bool {
    std::mem::forget(wk.take_cur_task());
    leave(wk);
    // SAFETY: see `Carriers`.
    if let Some(main) = unsafe { c.ending.replace(ptr::null()).as_ref() } {
        c.home().threads.put(c);
        main.ended.store(wk as *const _ as *mut _, Ordering::Release);
        main.notify();
        return true;
    }
    // SAFETY: see `Carriers`.
    match unsafe { c.heir.replace(ptr::null()).as_ref() } {
        Some(heir) => {
            c.home().threads.put(c);
            heir.grant(wk);
            true
        }
        None => {
            if c.main {
                c.home().threads.put(c);
            }
            wk.shared().threads.loop_ended();
            c.main
        }
    }
}

/// If the thread belongs to another pool, go on on one of `wk`'s own, on
/// `wk` still.
fn go_home<S: Switching>(wk: &UltWorker<S>) {
    // SAFETY: see `Carriers`.
    let Some(c) = (unsafe { wk.threads.carrier.get().as_ref() }) else { return };
    if ptr::eq(c.home, wk.shared()) {
        return;
    }
    c.heir.set(take_spare(wk.shared()));
    // (Not always the loop: a task that yields may play a worker too.)
    wk.suspend_to_cont(base_of(wk), |wk, prev| wk.threads.first.set(Some(prev)));
}

/// The own stack of `wk`'s thread, to go back to.
fn base_of<S: Switching>(wk: &UltWorker<S>) -> SuspendedTaskToken<S::Desc> {
    let p = wk.threads.carrier.get();
    // SAFETY: see `Carriers`.
    let c = unsafe { &*p };
    c.base.take().unwrap_or_else(|| {
        // The thread that started the pool: its stack is a task of the pool
        // like any other, so it gets one to sleep on.  (Not from a pool of
        // descriptors: `wk` may be a worker of another pool.)
        debug_assert!(c.main);
        let stack = S::StackAlloc::alloc_stack(S::STACK_SIZE).into();
        let payload = <S::Desc as TaskDescAlloc>::alloc_with(stack, false);
        // SAFETY: fresh; freed by `finish_on_main`.
        let t = unsafe { SuspendedTaskToken::from_raw(Node::wrap_fresh(0, 0, payload)) };
        // SAFETY: `c` outlives the stack.
        let t = unsafe { prepare(t, wk, base_entry::<S>, p as *mut ()) };
        c.desc.set(t.desc());
        t
    })
}

unsafe fn new_task<S: Switching>(
    wk: &UltWorker<S>,
    entry: unsafe extern "C" fn(Transfer, *mut ()) -> !,
    arg: *mut (),
) -> SuspendedTaskToken<S::Desc> {
    // SAFETY: the caller's contract.
    unsafe { prepare(wk.alloc_task(false), wk, entry, arg) }
}

/// Make the fresh task `t` start with `entry(_, arg)`.
unsafe fn prepare<S: Switching>(
    mut t: SuspendedTaskToken<S::Desc>,
    wk: &UltWorker<S>,
    entry: unsafe extern "C" fn(Transfer, *mut ()) -> !,
    arg: *mut (),
) -> SuspendedTaskToken<S::Desc> {
    t.commit_as_ctx();
    t.set_external_queue(wk.external_queue() as *const _);
    let top = align_down(t.as_desc().stack_top() as usize, STACK_ALIGN) as *mut u8;
    // SAFETY: the caller's contract.
    t.set_ctx(unsafe { S::Ctx::make_context(top, entry, arg) }.0);
    t
}

/// What both supported ABIs ask of a stack pointer at a call.
const STACK_ALIGN: usize = 16;

unsafe extern "C" fn base_entry<S: Switching>(_: Transfer, arg: *mut ()) -> ! {
    // SAFETY: from `base_of`.
    let c = unsafe { &*(arg as *const Carrier<S>) };
    let wk = UltWorker::<S>::current().expect("cmpth: worker vanished");
    back(c, wk);
    serve(c);
    unreachable!("cmpth: the starting thread was retired")
}

/// The loop of the starting thread's worker has ended, maybe on another
/// thread: go on on the starting one, alone.
fn finish_on_main<S: Switching>(wk: &UltWorker<S>) {
    let shared = wk.shared();
    let main = shared.threads.main.get();
    if !ptr::eq(wk.threads.carrier.get(), main) {
        // SAFETY: see `Carriers`.
        let (c, main) = unsafe { (&*wk.threads.carrier.get(), &*main) };
        c.ending.set(main);
        wk.suspend_to_cont(base_of(wk), |wk, prev| wk.set_root_cont(prev));
    }
    // Until then a worker may still change its thread.
    shared.threads.wait_ended(shared.workers.len() - 1);
    shared.threads.retire();
    let threads = std::mem::take(&mut *shared.threads.made.lock());
    for h in threads {
        JoinHandleLike::join(h);
    }
    // SAFETY: see `Carriers`; the starting thread's.
    if let Some(t) = unsafe { &*main }.base.take() {
        // SAFETY: the stack from `base_of`, never to go on.
        unsafe { free_desc(t.into_raw()) };
    }
}

/// Run `f` on the calling task's stack and base thread without a worker,
/// after giving the worker away with `first` in its queue; then wait to be
/// given one by a [`giver`].
fn step_aside<S: Switching, R>(wk: &UltWorker<S>, first: Option<SuspendedTaskToken<S::Desc>>, f: impl FnOnce() -> R) -> R {
    // SAFETY: see `Carriers`; checked by `can_step_aside`.
    let c = unsafe { &*wk.threads.carrier.get() };
    let to = take_spare(program_worker(wk).shared());
    if let Some(t) = first {
        wk.push(t.into());
    }
    let me = wk.take_cur_task().into_raw();
    leave(wk);
    to.grant(wk);
    let r = f();
    let wk = c.wait_granted();
    enter(c, wk);
    // SAFETY: from `into_raw` above; in no token since.
    wk.set_cur_task(unsafe { RunningTaskToken::from_raw(me) });
    r
}

/// Whether the current task can give its worker away: not in a pool without
/// stacks, nor while an idle worker of another system plays this one, which
/// [`own_thread`] ends.
fn can_step_aside<S: Switching>(wk: &UltWorker<S>) -> bool {
    !wk.threads.carrier.get().is_null() && !wk.loop_task.get().is_null()
}

/// Go on where [`can_step_aside`], if waiting helps; whether so.
fn own_thread<S: Switching>() -> bool {
    let mut asked = false;
    loop {
        let wk = UltWorker::<S>::current().expect("cmpth: worker vanished");
        let want = &wk.threads.want_own;
        if can_step_aside(wk) {
            if asked {
                want.set(want.get() - 1);
            }
            return true;
        }
        if !wk.background {
            return false;
        }
        if !asked {
            want.set(want.get() + 1);
            asked = true;
        }
        wk.yield_now();
    }
}

struct Give<S: WorkerSystem + PoolSystem, F, R> {
    to: *const Carrier<S>,
    f: Cell<Option<F>>,
    out: Cell<Option<std::thread::Result<R>>>,
}

/// Runs `f`, then gives the worker it is on to `to`.
unsafe extern "C" fn giver<S: Switching, F, R>(_: Transfer, arg: *mut ()) -> !
where
    F: FnOnce() -> R,
{
    // SAFETY: on the stack of the thread that waits for this.
    let g = unsafe { &*(arg as *const Give<S, F, R>) };
    let f = g.f.take().expect("cmpth: a task ran twice");
    g.out.set(Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))));
    let movable = own_thread::<S>();
    assert!(movable, "cmpth: a pool lost its stacks");
    let wk = UltWorker::<S>::current().expect("cmpth: worker vanished");
    let me = wk.cur_task();
    let base = base_of(wk);
    // SAFETY: see `Carriers`.
    unsafe { &*wk.threads.carrier.get() }.heir.set(g.to);
    // SAFETY: nothing runs on this stack any more.
    wk.exit_to_cont(base, move |wk| unsafe { wk.free_task(me) })
}

fn unwrap<R>(r: Option<std::thread::Result<R>>) -> R {
    match r.expect("cmpth: a task did not run") {
        Ok(r) => r,
        Err(e) => std::panic::resume_unwind(e),
    }
}

/// [`StackfulBlockingSystem::blocking`](crate::traits::StackfulBlockingSystem::blocking).
fn blocking<S: Switching, R>(f: impl FnOnce() -> R) -> R {
    use crate::resumable::common::external_queue::ExternalWakeQueue;
    if UltWorker::<S>::current().is_none() || !own_thread::<S>() {
        return f();
    }
    let wk = UltWorker::<S>::current().expect("cmpth: worker vanished");
    wk.own_stack();
    let queue = wk.external_queue() as *const S::ExternalQueue;
    fn nothing() {}
    let g = Give::<S, fn(), ()> { to: wk.threads.carrier.get(), f: Cell::new(Some(nothing)), out: Cell::new(None) };
    // SAFETY: `g` outlives the task, which ends by granting us a worker.
    let t = unsafe { new_task(wk, giver::<S, fn(), ()>, &g as *const _ as *mut ()) };
    let r = step_aside(wk, None, || {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        // SAFETY: the pool cannot finish while this task runs.
        unsafe { &*queue }.push(t);
        r
    });
    unwrap(Some(r))
}

/// [`StackfulBlockingSystem::elsewhere`](crate::traits::StackfulBlockingSystem::elsewhere).
fn elsewhere<S: Switching, R, F>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    let Some(wk) = UltWorker::<S>::current() else { return f() };
    if !can_step_aside(wk) {
        return f();
    }
    wk.own_stack();
    let g = Give::<S, F, R> { to: wk.threads.carrier.get(), f: Cell::new(Some(f)), out: Cell::new(None) };
    // SAFETY: as in `blocking`.
    let t = unsafe { new_task(wk, giver::<S, F, R>, &g as *const _ as *mut ()) };
    step_aside(wk, Some(t), || ());
    unwrap(g.out.take())
}
