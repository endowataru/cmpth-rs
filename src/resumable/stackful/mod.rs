//! Machinery only a genuinely stackful (real context-switch) system needs.

pub(crate) mod carrier;
pub mod context;
pub mod desc;
pub mod init;
pub(crate) mod loop_stack;
pub mod suspended;
pub mod sync;
pub mod system;
pub mod thread;
pub mod tls;
pub mod waker;
pub mod worker;
