//! Machinery only a genuinely stackful (real context-switch) system needs.

pub mod context;
pub mod desc;
pub(crate) mod duty_home;
pub mod init;
pub mod suspended;
pub mod sync;
pub mod system;
pub mod thread;
pub mod tls;
pub mod waker;
pub mod worker;
