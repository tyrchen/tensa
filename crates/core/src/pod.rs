//! Sealed plain-old-data element trait for typed GPU host buffer copies.

use half::{bf16, f16};

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for i16 {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for u64 {}
    impl Sealed for i64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for half::f16 {}
    impl Sealed for half::bf16 {}
}

/// Plain-old-data numeric element safe to copy byte-for-byte between host slices and GPU buffers.
pub trait PodElement: sealed::Sealed + Copy + Default + 'static {}

impl PodElement for u8 {}
impl PodElement for i8 {}
impl PodElement for u16 {}
impl PodElement for i16 {}
impl PodElement for u32 {}
impl PodElement for i32 {}
impl PodElement for u64 {}
impl PodElement for i64 {}
impl PodElement for f32 {}
impl PodElement for f64 {}
impl PodElement for f16 {}
impl PodElement for bf16 {}
