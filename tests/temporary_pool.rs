//! A pool brought up and torn down around a short batch (an OS thread that
//! becomes a one-worker pool for a few tasks, then a plain thread again)
//! must free its scheduler and reuse the task stacks of the pool before it.

use std::sync::atomic::{AtomicUsize, Ordering};

use cmpth::{
    HeapStack, SpawnableStackfulTaskSystem, StackAlloc, StackfulBuilder,
    StackfulInitSystem, UltDualConfig, UltDualSystem,
};

static STACKS: AtomicUsize = AtomicUsize::new(0);

/// [`HeapStack`], counting the stacks it hands out.
pub struct CountingStack;

impl StackAlloc for CountingStack {
    type Mem = <HeapStack as StackAlloc>::Mem;
    fn alloc_stack(size: usize) -> Self::Mem {
        STACKS.fetch_add(1, Ordering::Relaxed);
        HeapStack::alloc_stack(size)
    }
}

pub struct Counting;
cmpth::worker_tls_anchor!(Counting);
cmpth::impl_with_defaults! {
    impl UltDualConfig for Counting {
        type Alloc = CountingStack;
    }
}
type S = UltDualSystem<Counting>;

fn batch(tasks: usize) {
    let guard = S::builder().workers(1).init();
    let hs: Vec<_> = (0..tasks).map(|i| S::spawn(move || i * 2)).collect();
    for (i, h) in hs.into_iter().enumerate() {
        assert_eq!(h.join().unwrap(), i * 2);
    }
    drop(guard);
}

#[test]
fn repeated_init_reuses_stacks() {
    batch(4);
    let warm = STACKS.load(Ordering::Relaxed);
    for _ in 0..1000 {
        batch(4);
    }
    // A pool that leaked (never dropped) leaves nothing to reuse, so every
    // batch would allocate its stacks again.
    assert_eq!(STACKS.load(Ordering::Relaxed), warm, "a torn-down pool's stacks were not reused");
}
