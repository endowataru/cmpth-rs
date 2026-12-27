//! `OsSystem`: the bottom-level implementation of [`SpawnableStackfulTaskSystem`], backed directly
//! by OS threads (`std::thread` + `std::sync`).  Every ULT scheduler is
//! parameterized by a base system; `OsSystem` is the base of the first level.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

use std::task::Context;

use crate::traits::{BarrierWaitResult, Delegator, DelegatorConsumer, StackfulBarrier, StackfulMutex, Poller};
use crate::traits::common::{Resumable, TaskSystem, TlsSlot};
use crate::traits::component::stackful::noop_waker;
use crate::traits::stackful::{
    BlockOnSystem, DelegationSystem, JoinHandleLike, NestableSystem, StackfulSyncSystem,
    SuspendableSystem, SpawnableStackfulTaskSystem,
};

// ---------------------------------------------------------------------------
// OsPoller — busy-polling Poller for OsSystem
// ---------------------------------------------------------------------------

pub struct OsPoller {
    waker: std::task::Waker,
}

impl Poller for OsPoller {
    fn new() -> Self {
        OsPoller { waker: noop_waker() }
    }

    fn context<'a>(&'a self) -> Context<'a> {
        Context::from_waker(&self.waker)
    }

    fn wait(&self) {
        std::thread::yield_now();
    }
}

/// Number of CPUs available to this process, per
/// [`std::thread::available_parallelism`] (falls back to `1` if the OS
/// can't report it). Shared by [`OsSystem::num_workers`] and by callers
/// (e.g. benchmarks) that want to size a worker-count sweep to the actual
/// machine instead of a hardcoded list.
pub fn available_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

// ---------------------------------------------------------------------------
// OsSystem
// ---------------------------------------------------------------------------

pub struct OsSystem;

impl TaskSystem for OsSystem {
    // No managed worker pool -- any code can call `std::thread::spawn`
    // freely, so there's no stable per-thread index to report.
    fn worker_num() -> usize {
        0
    }

    fn num_workers() -> usize {
        available_parallelism()
    }
}

impl SpawnableStackfulTaskSystem for OsSystem {
    fn yield_now() {
        std::thread::yield_now();
    }

    type JoinHandle<T: Send + 'static> = std::thread::JoinHandle<T>;

    fn spawn<T, F>(f: F) -> std::thread::JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        std::thread::spawn(f)
    }
}

/// Every task has an OS thread, so every task proceeds.
impl crate::traits::StackfulBackgroundSystem for OsSystem {
    fn background<T, F>(f: F) -> std::thread::JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        std::thread::spawn(f)
    }
}

impl BlockOnSystem for OsSystem {
    type Poller = OsPoller;
}

impl StackfulSyncSystem for OsSystem {
    type Mutex<T: Send> = OsMutex<T>;
    type Barrier = OsBarrier;
}

impl SuspendableSystem for OsSystem {
    type SuspendedThread = OsSuspendedThread;
}

impl DelegationSystem for OsSystem {
    type Delegator<C: DelegatorConsumer<Self>> = OsDelegator<C>;
}

impl crate::traits::PostingSystem for OsSystem {
    type PostConfig = crate::resumable::common::sync::post::DefaultPostConfig;
}

impl crate::traits::DutySystem for OsSystem {
    type Duties = crate::resumable::common::duty::GlobalDuties;
}

impl NestableSystem for OsSystem {
    type ThreadSpecific<T: 'static> = OsTls<T>;
}

impl<T: Send + 'static> JoinHandleLike<T> for std::thread::JoinHandle<T> {
    fn join(self) -> T {
        match self.join() {
            Ok(v) => v,
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

// ---------------------------------------------------------------------------
// OsTls — per-OS-thread pointer slot
// ---------------------------------------------------------------------------

// All `OsTls` instances share one `thread_local!` array; each instance owns
// a process-wide slot index in it.  This keeps the number of real OS TLS
// variables at exactly one, no matter how many systems are stacked.
//
// The array is fixed-size and `Cell`-based (rather than `RefCell<Vec>`) so
// that `get` — on the spawn/join hot path via `UltWorker::current()` — is a
// TLS base load plus an indexed pointer load, with no borrow bookkeeping and
// no lazy-init branches beyond the slot lookup.  One slot is consumed per
// system the process uses; the systems after the first `FAST_SLOTS` find
// theirs in a growable table, a little slower.
const FAST_SLOTS: usize = 16;

thread_local! {
    static OS_TLS_SLOTS: [std::cell::Cell<*mut ()>; FAST_SLOTS] =
        const { [const { std::cell::Cell::new(std::ptr::null_mut()) }; FAST_SLOTS] };

    /// The slots from `FAST_SLOTS` on.
    static MORE_SLOTS: std::cell::RefCell<Vec<*mut ()>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn slot_get(slot: usize) -> *mut () {
    OS_TLS_SLOTS.with(|v| match v.get(slot) {
        Some(c) => c.get(),
        None => more_get(slot - FAST_SLOTS),
    })
}

#[inline]
fn slot_set(slot: usize, p: *mut ()) {
    OS_TLS_SLOTS.with(|v| match v.get(slot) {
        Some(c) => c.set(p),
        None => more_set(slot - FAST_SLOTS, p),
    })
}

/// Null for a slot never set, and once the exiting thread's table is gone.
#[cold]
#[inline(never)]
fn more_get(i: usize) -> *mut () {
    MORE_SLOTS.try_with(|v| v.borrow().get(i).copied()).ok().flatten().unwrap_or(std::ptr::null_mut())
}

#[cold]
#[inline(never)]
fn more_set(i: usize, p: *mut ()) {
    let done = MORE_SLOTS.try_with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= i {
            v.resize(i + 1, std::ptr::null_mut());
        }
        v[i] = p;
    });
    // Without the table every slot reads as null already.
    assert!(done.is_ok() || p.is_null(), "cmpth: a system was started while its OS thread exits");
}

static NEXT_OS_TLS_SLOT: AtomicUsize = AtomicUsize::new(0);

#[repr(transparent)]
pub struct OsTls<T> {
    anchor: crate::traits::common::TlsAnchor,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T> Default for OsTls<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> OsTls<T> {
    pub const fn new() -> Self {
        OsTls {
            anchor: crate::traits::common::TlsAnchor::new(),
            _marker: PhantomData,
        }
    }

    /// Fast path: a single `Relaxed` load against the (normally already
    /// eagerly-assigned, via [`warm_up`](Self::warm_up)) cached index — no
    /// `OnceLock`-style state check. Falls back to [`assign_slot`] only if
    /// nobody has assigned one yet.
    #[inline]
    fn slot(&self) -> usize {
        let s = self.anchor.index.load(Ordering::Relaxed);
        if s != crate::traits::common::TLS_ANCHOR_UNASSIGNED {
            s
        } else {
            self.assign_slot()
        }
    }

    /// Race-safe, one-time assignment: a plain `fetch_add` for a new index
    /// plus a CAS to publish it, not `OnceLock`. Sound because the
    /// "compute" step here is a wait-free, always-succeeds atomic increment
    /// (no arbitrary/blocking user closure like a general `OnceLock` has to
    /// support) — if two threads race here, the loser's fetched-but-unused
    /// index is simply wasted (never a correctness issue, and in practice
    /// this only happens if `warm_up` wasn't called before concurrent first
    /// use, which the scheduler's setup path avoids).
    #[cold]
    fn assign_slot(&self) -> usize {
        loop {
            let cur = self.anchor.index.load(Ordering::Relaxed);
            if cur != crate::traits::common::TLS_ANCHOR_UNASSIGNED {
                return cur;
            }
            let candidate = NEXT_OS_TLS_SLOT.fetch_add(1, Ordering::Relaxed);
            if self
                .anchor
                .index
                .compare_exchange(
                    crate::traits::common::TLS_ANCHOR_UNASSIGNED,
                    candidate,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                return candidate;
            }
        }
    }
}

impl<T: 'static> TlsSlot<T> for OsTls<T> {
    const INIT: Self = OsTls::new();

    fn from_anchor(anchor: &'static crate::traits::common::TlsAnchor) -> &'static Self {
        // Sound: repr(transparent) over TlsAnchor (PhantomData is a ZST).
        unsafe { &*(anchor as *const _ as *const Self) }
    }

    // `inline(never)` is load-bearing, not a size tweak: if this body is
    // inlined, LLVM may CSE the thread-local base address across a context
    // switch (the switch is an opaque extern "C" call, so the compiler assumes
    // the OS thread cannot change underneath it).  A ULT that suspends on one
    // worker thread and resumes on another would then read the *old* thread's
    // slots.  An opaque call boundary forces a fresh TLS lookup per call.
    #[inline(never)]
    fn get(&self) -> *mut T {
        let slot = self.slot();
        slot_get(slot).cast()
    }

    #[inline(never)]
    fn set(&self, p: *mut T) {
        let slot = self.slot();
        slot_set(slot, p.cast());
    }

    // Safe to inline: callers of this method (see the trait doc comment)
    // have already proven the OS thread can't change underneath them, so
    // there is no context switch for the compiler to CSE the TLS base
    // address across in the first place.
    #[inline]
    fn get_inline(&self) -> *mut T {
        let slot = self.slot();
        slot_get(slot).cast()
    }

    // Resolve the array index now, single-threaded, before any worker OS
    // thread can race to assign it — see `Scheduler::new`'s callers, which
    // call this on the constructing thread before spawning workers.
    fn warm_up(&self) {
        self.slot();
    }
}

// ---------------------------------------------------------------------------
// std::sync newtypes (required for trait coherence)
// ---------------------------------------------------------------------------

pub struct OsMutex<T>(std::sync::Mutex<T>);

impl<T: Send> StackfulMutex<T> for OsMutex<T> {
    type Guard<'a>
        = std::sync::MutexGuard<'a, T>
    where
        Self: 'a,
        T: 'a;

    fn new(val: T) -> Self {
        OsMutex(std::sync::Mutex::new(val))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, T> {
        self.0.lock().unwrap()
    }
}

/// Condvar paired with [`OsMutex`]. Not part of any generic trait: never used
/// generically through `S::Mutex`, only via this concrete type, so its
/// interface is inherent methods rather than a `Condvar` trait.
pub struct OsCondvar(std::sync::Condvar);

impl OsCondvar {
    pub fn new() -> Self {
        OsCondvar(std::sync::Condvar::new())
    }

    pub fn wait<'a, T>(&self, guard: std::sync::MutexGuard<'a, T>) -> std::sync::MutexGuard<'a, T> {
        self.0.wait(guard).unwrap()
    }

    pub fn notify_one(&self) {
        self.0.notify_one();
    }

    pub fn notify_all(&self) {
        self.0.notify_all();
    }
}

impl Default for OsCondvar {
    fn default() -> Self {
        Self::new()
    }
}

pub struct OsBarrier(std::sync::Barrier);

impl StackfulBarrier for OsBarrier {
    fn new(count: usize) -> Self {
        OsBarrier(std::sync::Barrier::new(count))
    }

    fn wait(&self) -> BarrierWaitResult {
        BarrierWaitResult { is_leader: self.0.wait().is_leader() }
    }
}

// ---------------------------------------------------------------------------
// OsSuspendedThread — OS-level parker for use in OsDelegator
// ---------------------------------------------------------------------------

// Interior mutability (rather than the plain `Option<Arc<OsParker>>` field
// this used to be) is what lets this type implement `Resumable<OsSystem>`
// with `&self`-based `notify`/`is_set`: a concurrent notifier needs to be
// able to take the parked continuation through a shared reference, the same
// way the ULT-side wait slots use an atomic slot for it. A plain
// `std::sync::Mutex` is fine here (unlike on the ULT hot path) — this is
// the OS-thread parking path, already paying for a real futex/condvar wait.
#[derive(Default)]
pub struct OsSuspendedThread {
    inner: std::sync::Mutex<Option<std::sync::Arc<OsParker>>>,
}

struct OsParker {
    ready: std::sync::Mutex<bool>,
    cv:    std::sync::Condvar,
}

impl OsSuspendedThread {
    fn parker() -> std::sync::Arc<OsParker> {
        std::sync::Arc::new(OsParker {
            ready: std::sync::Mutex::new(false),
            cv:    std::sync::Condvar::new(),
        })
    }

    /// Park the current OS thread; `f` runs before blocking (release any
    /// lock protecting this slot inside it — same contract as
    /// `StackfulResumable::wait_with`).
    ///
    /// Park/wake protocol, unchanged from before this type moved to
    /// interior mutability: `ready` is set under `p.ready`'s lock and then
    /// `notify_one()`d; the waiter loops on the condvar until `ready`, so a
    /// `notify()` that lands anywhere between `self.inner` being published
    /// here and the `cv.wait` loop starting is never lost.
    pub fn wait_with<F: FnOnce()>(&self, f: F) {
        let p = Self::parker();
        *self.inner.lock().unwrap() = Some(p.clone());
        f();
        {
            let mut ready = p.ready.lock().unwrap();
            while !*ready {
                ready = p.cv.wait(ready).unwrap();
            }
        }
        // `p.ready`'s guard is dropped above *before* reacquiring
        // `self.inner`: `notify` takes those two locks in the opposite order
        // (`self.inner` then `p.ready`), so holding both here in this order
        // would be a lock-order inversion. It is not reachable today — the
        // only way out of the loop above is a `notify` that already
        // `take()`d the parker, so a concurrent `notify` finds `None` and
        // never reaches for `p.ready` — but that safety rests on an
        // invariant two functions apart, which is not worth relying on for
        // a reset that costs nothing to sequence correctly.
        *self.inner.lock().unwrap() = None;
    }
}

impl Resumable<OsSystem> for OsSuspendedThread {
    fn is_set(&self) -> bool {
        self.inner.lock().unwrap().is_some()
    }

    /// Take whatever parker is currently parked here (if any) and wake it.
    /// `&self`, not consuming: a concurrent caller may race to `notify`
    /// while another is still inside `wait_with`'s `f()`, same as the
    /// ULT-side wait slots.
    fn notify(&self) {
        if let Some(p) = self.inner.lock().unwrap().take() {
            *p.ready.lock().unwrap() = true;
            p.cv.notify_one();
        }
    }
}

unsafe impl Send for OsSuspendedThread {}

/// OS threads cannot jump into each other: `enter` wakes, `swap` parks on
/// `self` after waking `next`.
impl crate::traits::StackfulResumable<OsSystem> for OsSuspendedThread {
    fn wait_with<F: FnOnce()>(&self, f: F) {
        OsSuspendedThread::wait_with(self, f)
    }

    fn wait_with_cond<F: FnOnce() -> bool>(&self, f: F) {
        let p = Self::parker();
        *self.inner.lock().unwrap() = Some(p.clone());
        if !f() {
            let mut g = self.inner.lock().unwrap();
            if g.as_ref().is_some_and(|q| std::sync::Arc::ptr_eq(q, &p)) {
                *g = None;
                return;
            }
        }
        let mut ready = p.ready.lock().unwrap();
        while !*ready {
            ready = p.cv.wait(ready).unwrap();
        }
    }

    fn enter(&self) {
        self.notify();
    }

    fn swap(&self, next: &Self) {
        OsSuspendedThread::wait_with(self, || next.notify());
    }
}

// ---------------------------------------------------------------------------
// OsDelegator — delegator backed by OS mutex + condvar
// ---------------------------------------------------------------------------

// Every call runs inline, under the mutex: an OS thread waiting for the
// mutex costs no more than one sleeping until another thread has run its
// request.  The consumer thread only polls `progress` while deferred calls
// are outstanding.

struct OsDelegatorInner<C: DelegatorConsumer<OsSystem>> {
    consumer: C,
    finished: bool,
}

/// State shared with the consumer thread.
struct OsDelegatorShared<C: DelegatorConsumer<OsSystem>> {
    inner: std::sync::Mutex<OsDelegatorInner<C>>,
    cv:    std::sync::Condvar,
}

pub struct OsDelegator<C: DelegatorConsumer<OsSystem>> {
    shared: std::sync::Arc<OsDelegatorShared<C>>,
    th:     Option<std::thread::JoinHandle<()>>,
}

unsafe impl<C: DelegatorConsumer<OsSystem>> Send for OsDelegator<C> {}
unsafe impl<C: DelegatorConsumer<OsSystem>> Sync for OsDelegator<C> {}

impl<C: DelegatorConsumer<OsSystem>> OsDelegator<C> {
    fn consumer_loop(shared: &OsDelegatorShared<C>) {
        let (inner, cv) = (&shared.inner, &shared.cv);
        loop {
            let mut guard = inner.lock().unwrap();
            while !guard.finished && !guard.consumer.is_active() {
                guard = cv.wait(guard).unwrap();
            }
            if guard.finished {
                break;
            }
            let ready = guard.consumer.progress();
            drop(guard);
            if let Some(r) = ready {
                // SAFETY: no queue nodes here.
                unsafe { r.notify() };
            }
        }
    }
}

impl<C: DelegatorConsumer<OsSystem>> Delegator<OsSystem, C> for OsDelegator<C> {
    fn start(consumer: C) -> std::pin::Pin<Box<Self>> {
        let shared = std::sync::Arc::new(OsDelegatorShared {
            inner: std::sync::Mutex::new(OsDelegatorInner { consumer, finished: false }),
            cv: std::sync::Condvar::new(),
        });
        let s2 = std::sync::Arc::clone(&shared);
        let th = std::thread::spawn(move || Self::consumer_loop(&s2));
        Box::pin(OsDelegator { shared, th: Some(th) })
    }

    fn call(&self, req: C::Request<'_>) -> C::Response {
        let slot = crate::traits::CallSlot::<OsSystem, C::Response>::default();
        let mut guard = self.shared.inner.lock().unwrap();
        let mut cx = slot.cx();
        match guard.consumer.execute(req, &mut cx) {
            std::task::Poll::Ready(v) => v,
            std::task::Poll::Pending => {
                debug_assert!(cx.is_deferred(), "OsDelegator: pending without defer");
                // Asleep before the consumer thread can complete it.
                slot.sth().wait_with(|| {
                    drop(guard);
                    self.shared.cv.notify_all();
                });
                unsafe { slot.take() }
            }
        }
    }

    fn with_lock<R>(&self, f: impl FnOnce(&mut C) -> R) -> R {
        f(&mut self.shared.inner.lock().unwrap().consumer)
    }
}

impl<C: DelegatorConsumer<OsSystem>> Drop for OsDelegator<C> {
    fn drop(&mut self) {
        self.shared.inner.lock().unwrap().finished = true;
        self.shared.cv.notify_all();
        if let Some(th) = self.th.take() {
            th.join().ok();
        }
    }
}

