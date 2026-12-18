//! A pool brought up and torn down around a short batch (an OS thread that
//! becomes a one-worker pool for a few tasks, then a plain thread again)
//! must free its scheduler, workers and task pools when dropped.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use cmpth::{DefaultDualTaskSystem as S, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};

/// The system allocator, counting the bytes in use.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn batch(tasks: usize) {
    let guard = S::builder().workers(1).init();
    let hs: Vec<_> = (0..tasks).map(|i| S::spawn(move || i * 2)).collect();
    for (i, h) in hs.into_iter().enumerate() {
        assert_eq!(h.join().unwrap(), i * 2);
    }
    drop(guard);
}

#[test]
fn dropped_pool_is_freed() {
    for _ in 0..10 {
        batch(4);
    }
    let warm = LIVE.load(Ordering::Relaxed);
    for _ in 0..200 {
        batch(4);
    }
    // A leaked pool keeps its scheduler, worker and task pool (kilobytes
    // each time); allow only a little noise from lazily grown globals.
    let grown = LIVE.load(Ordering::Relaxed) - warm;
    assert!(grown < 16 * 1024, "{grown} bytes still in use after 200 pools");
}
