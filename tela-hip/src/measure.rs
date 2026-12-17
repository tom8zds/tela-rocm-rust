//! Request-local counters for the single render thread. No device fences.
use crate::HipMemcpyKind;
use std::{
    cell::Cell,
    marker::PhantomData,
    rc::Rc,
    time::{Duration, Instant},
};

#[derive(Default, Clone, Copy)]
pub struct Counters {
    pub h2d: u64,
    #[cfg(test)]
    pub h2d_calls: u64,
    pub d2h: u64,
    #[cfg(test)]
    pub device_alloc_calls: u64,
    pub device_alloc: Duration,
    pub pinned_alloc: Duration,
    pub pinned_stage: Duration,
    pub copy_h2d: Duration,
    pub reference_preprocess: Duration,
    pub vision: Duration,
    pub reference_vae: Duration,
    pub text: Duration,
    pub refiner: Duration,
}
thread_local! { static ACTIVE: Cell<Option<Counters>> = const { Cell::new(None) }; }

// A guard cannot move to another thread. Failed requests also restore the scope.
pub struct Scope(Option<Counters>, PhantomData<Rc<()>>);
impl Scope {
    pub fn start() -> Self {
        Self(ACTIVE.replace(Some(Counters::default())), PhantomData)
    }
    pub fn snapshot(&self) -> Counters {
        ACTIVE.get().unwrap()
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}
fn update(f: impl FnOnce(&mut Counters)) {
    if let Some(mut c) = ACTIVE.get() {
        f(&mut c);
        ACTIVE.set(Some(c));
    }
}
#[cfg(test)]
pub(crate) fn device_allocation() {
    update(|c| c.device_alloc_calls += 1);
}
pub(crate) fn transfer(kind: HipMemcpyKind, bytes: usize) {
    update(|c| match kind {
        HipMemcpyKind::HostToDevice => {
            c.h2d += bytes as u64;
            #[cfg(test)]
            {
                c.h2d_calls += 1;
            }
        }
        HipMemcpyKind::DeviceToHost => c.d2h += bytes as u64,
        _ => (),
    });
}
/// Only use for disjoint wall-clock spans. Copy counts are independent.
pub fn timed<T>(field: fn(&mut Counters) -> &mut Duration, f: impl FnOnce() -> T) -> T {
    if ACTIVE.get().is_none() {
        return f();
    }
    let start = Instant::now();
    let result = f();
    let elapsed = start.elapsed();
    update(|c| *field(c) += elapsed);
    result
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_scope_is_request_and_thread_local() {
        use HipMemcpyKind::*;
        transfer(HostToDevice, 1024);
        let scope = Scope::start();
        timed(|c| &mut c.text, || transfer(HostToDevice, 7));
        std::thread::spawn(|| transfer(DeviceToHost, 40))
            .join()
            .unwrap();
        {
            let nested = Scope::start();
            device_allocation();
            assert_eq!(nested.snapshot().device_alloc_calls, 1);
            transfer(DeviceToHost, 4);
            assert_eq!(nested.snapshot().d2h, 4);
        }
        assert_eq!(scope.snapshot().device_alloc_calls, 0);
        transfer(DeviceToHost, 3);
        assert_eq!((scope.snapshot().h2d, scope.snapshot().d2h), (7, 3));
        assert_eq!(scope.snapshot().h2d_calls, 1);
        drop(scope);
        assert!(ACTIVE.get().is_none());
    }
}
