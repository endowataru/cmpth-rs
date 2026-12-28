//! Machinery shared by all `resumable` flavors (stackful, stackless, dual)
//! alike.

pub mod deque;
pub mod desc;
pub mod dispatch;
pub(crate) mod background;
pub mod duty;
pub mod external_queue;
pub mod idle;
pub mod worker_hooks;
pub mod lookup;
pub mod observe;
pub mod pool;
pub mod scheduler;
pub mod stack;
pub mod steal;
pub mod sync;
pub mod system;
pub mod thread;
pub mod threads;
pub mod waker;
pub mod worker;
pub mod worker_core;
