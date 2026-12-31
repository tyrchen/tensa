//! Shared 1-step CPU/GPU async overlap state machine for solo (`B == 1`) autoregressive decode
//! actors (Nemotron, Gemma 4, Qwen 4, etc.).
//!
//! Enforces full lifecycle closure at the type boundary: once `submit_gpu` produces an in-flight
//! GPU handle `Pending`, `finish_gpu(ctx, pending)` is **unconditionally** awaited on every exit
//! path (`Continue`, `Finish`, or `Fail`) before returning, guaranteeing callers can never return
//! or reuse a KV/SSM cache slot while the GPU is still writing to it.
#![forbid(unsafe_code)]

/// Host-side decision made for step `t` while GPU step `t + 1` is executing concurrently.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OverlapHostDecision<Finish, Err> {
    /// Step `t` did not terminate the stream; accept step `t + 1`'s GPU output token.
    Continue,
    /// Step `t` completed cleanly (EOS, stop sequence, max tokens, or client cancellation);
    /// drain step `t + 1` on GPU and retire the request with `Finish`.
    Finish(Finish),
    /// Step `t` encountered a host-side error (e.g. detokenizer/channel failure); drain step
    /// `t + 1` on GPU and fail the request with `Err`.
    Fail(Err),
}

/// Terminal outcome of one overlapped decode step after the GPU handle has been fully drained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OverlapStepOutcome<Tok, Finish, Err> {
    /// Step `t` stayed active and step `t + 1` produced `Tok`.
    NextToken(Tok),
    /// Step `t` terminated cleanly with `Finish` (and step `t + 1` GPU work is fully drained).
    Finished(Finish),
    /// Either GPU submit, host processing, or GPU finish failed (with any in-flight GPU work
    /// already drained).
    Failed(Err),
}

/// Executes one 1-step CPU/GPU overlapped solo decode iteration over mutable actor state `ctx`:
/// 1. Calls `submit_gpu(ctx)` to enqueue step `t + 1` asynchronously.
/// 2. While the GPU executes step `t + 1`, calls `process_host(ctx)` to detokenize / stream / check
///    stop conditions for step `t`.
/// 3. **Unconditionally** calls `finish_gpu(ctx, pending)` to synchronize and drain the GPU before
///    resolving the final [`OverlapStepOutcome`].
pub(crate) fn run_solo_overlap_step<C, Pending, Tok, Finish, Err>(
    ctx: &mut C,
    submit_gpu: impl FnOnce(&mut C) -> Result<Pending, Err>,
    process_host: impl FnOnce(&mut C) -> OverlapHostDecision<Finish, Err>,
    finish_gpu: impl FnOnce(&mut C, Pending) -> Result<Tok, Err>,
) -> OverlapStepOutcome<Tok, Finish, Err> {
    let pending = match submit_gpu(ctx) {
        Ok(p) => p,
        Err(err) => return OverlapStepOutcome::Failed(err),
    };

    let host_decision = process_host(ctx);

    // Unconditionally drain the in-flight GPU handle before returning so caches are never
    // recycled or mutated while GPU kernels still reference them.
    let gpu_result = finish_gpu(ctx, pending);

    match host_decision {
        OverlapHostDecision::Finish(reason) => OverlapStepOutcome::Finished(reason),
        OverlapHostDecision::Fail(err) => OverlapStepOutcome::Failed(err),
        OverlapHostDecision::Continue => match gpu_result {
            Ok(next_tok) => OverlapStepOutcome::NextToken(next_tok),
            Err(err) => OverlapStepOutcome::Failed(err),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockCtx {
        host_called: bool,
        finish_called: bool,
        drained: bool,
    }

    #[test]
    fn overlap_step_continue_returns_next_token_after_gpu_drain() {
        let mut ctx = MockCtx::default();
        let out = run_solo_overlap_step(
            &mut ctx,
            |_| Ok::<u32, &'static str>(77),
            |c| {
                c.host_called = true;
                OverlapHostDecision::<&'static str, &'static str>::Continue
            },
            |c, handle| {
                assert_eq!(handle, 77);
                c.drained = true;
                Ok(42u32)
            },
        );
        assert!(ctx.host_called && ctx.drained);
        assert_eq!(out, OverlapStepOutcome::NextToken(42));
    }

    #[test]
    fn overlap_step_host_finish_still_drains_in_flight_gpu() {
        let mut ctx = MockCtx::default();
        let out = run_solo_overlap_step(
            &mut ctx,
            |_| Ok::<u32, &'static str>(99),
            |_| OverlapHostDecision::Finish("stop_sequence"),
            |c, handle| {
                assert_eq!(handle, 99);
                c.drained = true;
                Ok(123u32)
            },
        );
        assert!(ctx.drained, "GPU must be drained before Finish returns");
        assert_eq!(out, OverlapStepOutcome::Finished("stop_sequence"));
    }

    #[test]
    fn overlap_step_host_fail_still_drains_in_flight_gpu() {
        let mut ctx = MockCtx::default();
        let out = run_solo_overlap_step(
            &mut ctx,
            |_| Ok::<u32, &'static str>(11),
            |_| OverlapHostDecision::<&'static str, &'static str>::Fail("detok_err"),
            |c, handle| {
                assert_eq!(handle, 11);
                c.drained = true;
                Err::<u32, _>("secondary_gpu_err")
            },
        );
        assert!(ctx.drained, "GPU must be drained even on host error");
        assert_eq!(out, OverlapStepOutcome::Failed("detok_err"));
    }

    #[test]
    fn overlap_step_submit_error_skips_host_and_finish() {
        let mut ctx = MockCtx::default();
        let out = run_solo_overlap_step(
            &mut ctx,
            |_| Err::<u32, &'static str>("submit_oom"),
            |c| {
                c.host_called = true;
                OverlapHostDecision::<&'static str, &'static str>::Continue
            },
            |c, _handle| {
                c.finish_called = true;
                Ok(0u32)
            },
        );
        assert!(!ctx.host_called);
        assert!(!ctx.finish_called);
        assert_eq!(out, OverlapStepOutcome::Failed("submit_oom"));
    }

    #[test]
    fn overlap_step_gpu_finish_error_propagates_on_continue() {
        let mut ctx = MockCtx::default();
        let out = run_solo_overlap_step(
            &mut ctx,
            |_| Ok::<u32, &'static str>(5),
            |_| OverlapHostDecision::<&'static str, &'static str>::Continue,
            |_, _| Err::<u32, &'static str>("cuda_launch_failed"),
        );
        assert_eq!(out, OverlapStepOutcome::Failed("cuda_launch_failed"));
    }

    #[test]
    fn overlap_step_mid_stream_cancel_and_error_drain_leaves_zero_ghost_state_for_followup() {
        struct PooledKvSim {
            gpu_inflight: bool,
            dirty_on_pool_return: bool,
            committed_tokens: Vec<u32>,
            speculative_gpu_slot_val: Option<u32>,
        }

        impl PooledKvSim {
            fn acquire_from_pool(&mut self) {
                assert!(
                    !self.gpu_inflight,
                    "cannot recycle KV slot while GPU work is still in flight"
                );
                if self.dirty_on_pool_return {
                    self.committed_tokens.clear();
                    self.speculative_gpu_slot_val = None;
                    self.dirty_on_pool_return = false;
                }
            }
        }

        let mut kv = PooledKvSim {
            gpu_inflight: false,
            dirty_on_pool_return: false,
            committed_tokens: Vec::new(),
            speculative_gpu_slot_val: None,
        };

        // Request 1: normal step followed by mid-stream client cancellation on step 2.
        kv.acquire_from_pool();
        let step1 = run_solo_overlap_step(
            &mut kv,
            |c| {
                c.gpu_inflight = true;
                c.speculative_gpu_slot_val = Some(101);
                Ok::<u32, &'static str>(1)
            },
            |_| OverlapHostDecision::<&'static str, &'static str>::Continue,
            |c, _| {
                c.gpu_inflight = false;
                Ok(202u32)
            },
        );
        assert_eq!(step1, OverlapStepOutcome::NextToken(202));
        kv.committed_tokens.push(101);

        let step2_cancel = run_solo_overlap_step(
            &mut kv,
            |c| {
                c.gpu_inflight = true;
                c.speculative_gpu_slot_val = Some(202);
                Ok::<u32, &'static str>(2)
            },
            |_| OverlapHostDecision::Finish("cancelled"),
            |c, _| {
                c.gpu_inflight = false;
                Ok(303u32)
            },
        );
        assert_eq!(step2_cancel, OverlapStepOutcome::Finished("cancelled"));
        assert!(!kv.gpu_inflight, "cancelled step must drain GPU handle");
        kv.dirty_on_pool_return = true;

        // Request 2: host error on step 1 still drains GPU and marks slot dirty.
        kv.acquire_from_pool();
        assert!(
            kv.committed_tokens.is_empty() && kv.speculative_gpu_slot_val.is_none(),
            "follow-up after cancel must see zero ghost state"
        );
        let req2_err = run_solo_overlap_step(
            &mut kv,
            |c| {
                c.gpu_inflight = true;
                c.speculative_gpu_slot_val = Some(404);
                Ok::<u32, &'static str>(3)
            },
            |_| OverlapHostDecision::<&'static str, &'static str>::Fail("utf8_err"),
            |c, _| {
                c.gpu_inflight = false;
                Ok(505u32)
            },
        );
        assert_eq!(req2_err, OverlapStepOutcome::Failed("utf8_err"));
        assert!(!kv.gpu_inflight, "host error must drain GPU handle");
        kv.dirty_on_pool_return = true;

        // Request 3: clean follow-up succeeds with zero ghost tokens from req 1 or req 2.
        kv.acquire_from_pool();
        assert!(kv.committed_tokens.is_empty());
        let req3 = run_solo_overlap_step(
            &mut kv,
            |c| {
                c.gpu_inflight = true;
                Ok::<u32, &'static str>(4)
            },
            |_| OverlapHostDecision::<&'static str, &'static str>::Continue,
            |c, _| {
                c.gpu_inflight = false;
                Ok(777u32)
            },
        );
        assert_eq!(req3, OverlapStepOutcome::NextToken(777));
        assert!(!kv.gpu_inflight);
    }
}
