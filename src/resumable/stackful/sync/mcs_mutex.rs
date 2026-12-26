use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering};

use crate::resumable::common::idle::is_every;
use crate::spin::SpinLock;
use crate::traits::{Resumable, StackfulMutex, StackfulResumable};
use crate::traits::StackfulParking;

// ---------------------------------------------------------------------------
// McsMutex
// ---------------------------------------------------------------------------

struct McsNode<S: StackfulParking> {
    next: AtomicPtr<McsNode<S>>,
    suspended: S::SuspendedThread,
}

/// The numbers of [`McsMutex`]; every item has a default, so a config names
/// only what it changes.
pub trait McsMutexConfig: 'static {
    /// An unlock that waits for the next owner to finish joining the queue
    /// spins, and yields to other tasks once every this many tries.  Not 0:
    /// the next owner may need this worker to finish.
    const YIELD_INTERVAL: u32 = 64;
}

/// The default [`McsMutexConfig`].
pub struct DefaultMcsMutexConfig;

impl McsMutexConfig for DefaultMcsMutexConfig {}

/// A queue (MCS) mutex.  `K`: see [`McsMutexConfig`].
pub struct McsMutex<S: StackfulParking, T: Send, K: McsMutexConfig = DefaultMcsMutexConfig> {
    tail: AtomicPtr<McsNode<S>>,
    data: UnsafeCell<T>,
    _config: PhantomData<fn() -> K>,
}

unsafe impl<S: StackfulParking, T: Send, K: McsMutexConfig> Send for McsMutex<S, T, K> {}
unsafe impl<S: StackfulParking, T: Send, K: McsMutexConfig> Sync for McsMutex<S, T, K> {}

pub struct McsMutexGuard<'a, S: StackfulParking, T: Send, K: McsMutexConfig = DefaultMcsMutexConfig> {
    mutex: &'a McsMutex<S, T, K>,
    node: Box<McsNode<S>>,
}

impl<S: StackfulParking, T: Send, K: McsMutexConfig> Deref for McsMutexGuard<'_, S, T, K> {
    type Target = T;
    fn deref(&self) -> &T { unsafe { &*self.mutex.data.get() } }
}

impl<S: StackfulParking, T: Send, K: McsMutexConfig> DerefMut for McsMutexGuard<'_, S, T, K> {
    fn deref_mut(&mut self) -> &mut T { unsafe { &mut *self.mutex.data.get() } }
}

impl<S: StackfulParking, T: Send, K: McsMutexConfig> Drop for McsMutexGuard<'_, S, T, K>
{
    fn drop(&mut self) {
        let node_ptr: *mut McsNode<S> = &mut *self.node;
        if self.mutex.tail
            .compare_exchange(node_ptr, null_mut(), Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return;
        }
        // The successor has swapped itself into `tail` but publishes
        // `node.next` only from its post-switch callback.  Under cooperative
        // scheduling that callback may be queued behind *this* task (e.g. a
        // nested system whose workers are ULTs), so a pure spin can starve it
        // forever: yield periodically to let the enqueuer run.
        const { assert!(K::YIELD_INTERVAL != 0, "McsMutexConfig::YIELD_INTERVAL must not be 0") };
        let mut next = self.node.next.load(Ordering::Acquire);
        let mut spins = 0u32;
        while next.is_null() {
            spins = spins.wrapping_add(1);
            if is_every(K::YIELD_INTERVAL, spins) {
                <S as crate::traits::SpawnableStackfulTaskSystem>::yield_now();
            } else {
                std::hint::spin_loop();
            }
            next = self.node.next.load(Ordering::Acquire);
        }
        unsafe { (*next).suspended.notify() };
    }
}

impl<S: StackfulParking, T: Send, K: McsMutexConfig> StackfulMutex<T> for McsMutex<S, T, K> {
    type Guard<'a> = McsMutexGuard<'a, S, T, K> where Self: 'a, T: 'a;

    fn new(val: T) -> Self {
        McsMutex { tail: AtomicPtr::new(null_mut()), data: UnsafeCell::new(val), _config: PhantomData }
    }

    fn lock(&self) -> McsMutexGuard<'_, S, T, K> {
        let mut node = Box::new(McsNode {
            next: AtomicPtr::new(null_mut()),
            suspended: S::SuspendedThread::default(),
        });
        let node_ptr: *mut McsNode<S> = &mut *node;
        let prev = self.tail.swap(node_ptr, Ordering::AcqRel);
        if !prev.is_null() {
            node.suspended.wait_with(move || {
                unsafe { (*prev).next.store(node_ptr, Ordering::Release) };
            });
        }
        McsMutexGuard { mutex: self, node }
    }
}

// ---------------------------------------------------------------------------
// McsCondvar
// ---------------------------------------------------------------------------

pub struct McsCondvar<S: StackfulParking> {
    waiters: SpinLock<VecDeque<S::SuspendedThread>>,
}

impl<S: StackfulParking> McsCondvar<S> {
    pub fn new() -> Self {
        McsCondvar { waiters: SpinLock::new(VecDeque::new()) }
    }

    /// Release `guard`, wait for a notification, then re-acquire and return
    /// a fresh guard.
    pub fn wait<'a, T: Send, K: McsMutexConfig>(&self, guard: McsMutexGuard<'a, S, T, K>) -> McsMutexGuard<'a, S, T, K> {
        let mutex = guard.mutex;
        let mut waiters = self.waiters.lock();
        waiters.push_back(S::SuspendedThread::default());
        let sth = waiters.back().unwrap() as *const S::SuspendedThread;
        unsafe { &*sth }.wait_with(move || {
            drop(waiters);
            drop(guard);
        });
        StackfulMutex::lock(mutex)
    }

    pub fn notify_one(&self) {
        if let Some(sth) = self.waiters.lock().pop_front() { sth.notify(); }
    }

    pub fn notify_all(&self) {
        let all: VecDeque<_> = std::mem::take(&mut *self.waiters.lock());
        for sth in all { sth.notify(); }
    }
}

impl<S: StackfulParking> Default for McsCondvar<S> {
    fn default() -> Self {
        Self::new()
    }
}
