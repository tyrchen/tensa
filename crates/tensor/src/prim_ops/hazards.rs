//! Exact RAW/WAW/WAR data-hazard inspection and exact queue-owned `Arc<PooledBuffer>` reference
//! counting for [`QueuedPrim`] (`clade:DES-504`, `clade:DES-539` §2B).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::Backend;

use super::QueuedPrim;
use crate::allocator::PooledBuffer;

impl<B: Backend> QueuedPrim<B> {
    /// Visits raw storage identities (`Arc::as_ptr` addresses) read and written by this op so
    /// [`crate::Device::flush`] inserts GPU barriers only on genuine RAW/WAW/WAR data hazards.
    pub(crate) fn visit_hazards(
        &self,
        mut on_read: impl FnMut(usize),
        mut on_write: impl FnMut(usize),
    ) {
        let id = |b: &Arc<PooledBuffer<B>>| Arc::as_ptr(b) as usize;
        match self {
            Self::StridedCopy { src, dst, .. }
            | Self::Unary { src, dst, .. }
            | Self::Softmax { src, dst, .. }
            | Self::Cast { src, dst, .. }
            | Self::CausalSoftmax { src, dst, .. } => {
                on_read(id(src));
                on_write(id(dst));
            }
            Self::Reduce {
                src, dst, partial, ..
            } => {
                on_read(id(src));
                if let Some(p) = partial {
                    on_read(id(p));
                    on_write(id(p));
                }
                on_write(id(dst));
            }
            Self::Binary { a, b, dst, .. } => {
                on_read(id(a));
                on_read(id(b));
                on_write(id(dst));
            }
            Self::Where {
                cond, a, b, dst, ..
            } => {
                on_read(id(cond));
                on_read(id(a));
                on_read(id(b));
                on_write(id(dst));
            }
            Self::Philox { dst, .. } => on_write(id(dst)),
            Self::IndexSelect {
                src, indices, dst, ..
            }
            | Self::Gather {
                src, indices, dst, ..
            } => {
                on_read(id(src));
                on_read(id(indices));
                on_write(id(dst));
            }
            Self::ScatterAdd {
                src, indices, dst, ..
            } => {
                on_read(id(src));
                on_read(id(indices));
                on_read(id(dst));
                on_write(id(dst));
            }
            Self::Bmm { a, b, c, beta, .. } | Self::BmmBf16 { a, b, c, beta, .. } => {
                on_read(id(a));
                on_read(id(b));
                if *beta != 0.0 {
                    on_read(id(c));
                }
                on_write(id(c));
            }
            Self::BmmNtBias { a, b, bias, c, .. } | Self::BmmNtBiasBf16 { a, b, bias, c, .. } => {
                on_read(id(a));
                on_read(id(b));
                on_read(id(bias));
                on_write(id(c));
            }
            Self::BmmNtBiasGelu {
                a,
                b,
                bias,
                pre,
                act,
                ..
            }
            | Self::BmmNtBiasGeluBf16 {
                a,
                b,
                bias,
                pre,
                act,
                ..
            } => {
                on_read(id(a));
                on_read(id(b));
                on_read(id(bias));
                on_write(id(pre));
                on_write(id(act));
            }
            Self::BmmStrided { a, b, c, params }
            | Self::BmmStridedBf16 {
                a, b, c, params, ..
            } => {
                on_read(id(a));
                on_read(id(b));
                if params.beta != 0.0 {
                    on_read(id(c));
                }
                on_write(id(c));
            }
            Self::Im2Col2d { x, col, .. } => {
                on_read(id(x));
                on_write(id(col));
            }
            Self::Col2Im2d { col, dx, .. } => {
                on_read(id(col));
                on_write(id(dx));
            }
            Self::AdamW {
                param, grad, m, v, ..
            } => {
                on_read(id(param));
                on_read(id(grad));
                on_read(id(m));
                on_read(id(v));
                on_write(id(param));
                on_write(id(m));
                on_write(id(v));
            }
            Self::AdamWForeach {
                table,
                params_bufs,
                grads_bufs,
                m_bufs,
                v_bufs,
                ..
            } => {
                on_read(id(table));
                for b in grads_bufs {
                    on_read(id(b));
                }
                for b in params_bufs.iter().chain(m_bufs).chain(v_bufs) {
                    on_read(id(b));
                    on_write(id(b));
                }
            }
            Self::RmsNormFwd { x, w, y, rstd, .. } => {
                on_read(id(x));
                on_read(id(w));
                on_write(id(y));
                on_write(id(rstd));
            }
            Self::RmsNormBwdDx {
                dy, x, w, rstd, dx, ..
            } => {
                on_read(id(dy));
                on_read(id(x));
                on_read(id(w));
                on_read(id(rstd));
                on_write(id(dx));
            }
            Self::RmsNormBwdDw {
                dy, x, rstd, dw, ..
            } => {
                on_read(id(dy));
                on_read(id(x));
                on_read(id(rstd));
                on_write(id(dw));
            }
            Self::LayerNormFwd {
                x,
                w,
                b,
                y,
                mean,
                rstd,
                ..
            } => {
                on_read(id(x));
                on_read(id(w));
                on_read(id(b));
                on_write(id(y));
                on_write(id(mean));
                on_write(id(rstd));
            }
            Self::LayerNormBwdDx {
                dy,
                x,
                w,
                mean,
                rstd,
                dx,
                ..
            } => {
                on_read(id(dy));
                on_read(id(x));
                on_read(id(w));
                on_read(id(mean));
                on_read(id(rstd));
                on_write(id(dx));
            }
            Self::LayerNormBwdDwDb {
                dy,
                x,
                mean,
                rstd,
                dw,
                db,
                params,
            } => {
                on_read(id(dy));
                on_read(id(x));
                on_read(id(mean));
                on_read(id(rstd));
                if (params.flags & 1) != 0 {
                    on_write(id(dw));
                }
                if (params.flags & 2) != 0 {
                    on_write(id(db));
                }
            }
            Self::SwiGluFwd { gate, up, out, .. } => {
                on_read(id(gate));
                on_read(id(up));
                on_write(id(out));
            }
            Self::SwiGluBwd {
                dy,
                gate,
                up,
                dgate,
                dup,
                ..
            } => {
                on_read(id(dy));
                on_read(id(gate));
                on_read(id(up));
                on_write(id(dgate));
                on_write(id(dup));
            }
            Self::SdpaFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdNaxFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdNaxFwdBf16 {
                q, k, v, o, lse, ..
            } => {
                on_read(id(q));
                on_read(id(k));
                on_read(id(v));
                on_write(id(o));
                on_write(id(lse));
            }
            Self::SdpaBshdBwd {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                dk,
                dv,
                ..
            } => {
                on_read(id(q));
                on_read(id(k));
                on_read(id(v));
                on_read(id(o));
                on_read(id(d_o));
                on_read(id(lse));
                on_write(id(dq));
                on_write(id(dk));
                on_write(id(dv));
            }
            Self::SdpaBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                ..
            }
            | Self::SdpaBshdNaxBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                ..
            } => {
                on_read(id(q));
                on_read(id(k));
                on_read(id(v));
                on_read(id(o));
                on_read(id(d_o));
                on_read(id(lse));
                on_write(id(dq));
                on_write(id(delta));
            }
            Self::SdpaBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                ..
            }
            | Self::SdpaBshdNaxBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                ..
            } => {
                on_read(id(q));
                on_read(id(k));
                on_read(id(v));
                on_read(id(d_o));
                on_read(id(lse));
                on_read(id(delta));
                on_write(id(dk));
                on_write(id(dv));
            }
            Self::SoftmaxBwd { dp, probs, ds, .. } => {
                on_read(id(dp));
                on_read(id(probs));
                on_write(id(ds));
            }
            Self::AdaLnModFwd { x, mod_all, y, .. } => {
                on_read(id(x));
                on_read(id(mod_all));
                on_write(id(y));
            }
            Self::RopeInterleavedBshd { x, cos, sin, y, .. }
            | Self::RopeHalfSplitBshd { x, cos, sin, y, .. } => {
                on_read(id(x));
                on_read(id(cos));
                on_read(id(sin));
                on_write(id(y));
            }
            Self::GroupedConv1d { x, w, bias, y, .. }
            | Self::GroupedConv1dNax64Bf16 { x, w, bias, y, .. } => {
                on_read(id(x));
                on_read(id(w));
                on_read(id(bias));
                on_write(id(y));
            }
            Self::AdaLnModBwdDx {
                dy, mod_all, dx, ..
            }
            | Self::GateAddBwdDx {
                dy, mod_all, dx, ..
            } => {
                on_read(id(dy));
                on_read(id(mod_all));
                on_write(id(dx));
            }
            Self::AdaLnModBwdDmod {
                dy, x, d_mod_all, ..
            }
            | Self::GateAddBwdDmod {
                dy, x, d_mod_all, ..
            } => {
                on_read(id(dy));
                on_read(id(x));
                on_read(id(d_mod_all));
                on_write(id(d_mod_all));
            }
            Self::GateAddFwd {
                res,
                x,
                mod_all,
                out,
                ..
            } => {
                on_read(id(res));
                on_read(id(x));
                on_read(id(mod_all));
                on_write(id(out));
            }
            Self::AffineScan1dFwd { a, u, s, .. } => {
                on_read(id(a));
                on_read(id(u));
                on_write(id(s));
            }
            Self::AffineScan1dBwd {
                a,
                s,
                grad_s,
                grad_a,
                grad_u,
                ..
            } => {
                on_read(id(a));
                on_read(id(s));
                on_read(id(grad_s));
                on_write(id(grad_a));
                on_write(id(grad_u));
            }
            Self::Ext(ext_op) => ext_op.visit_hazards(on_read, on_write),
        }
    }

    /// Returns the exact number of `Arc<PooledBuffer>` clones owned by `self` pointing to
    /// `target_id` (`Arc::as_ptr`). Exhaustive over all [`QueuedPrim`] variants so subtracting
    /// queue-owned references from `Arc::strong_count` can never over- or under-count
    /// (`clade:DES-539` §2B).
    #[must_use]
    pub(crate) fn count_storage_refs(&self, target_id: usize) -> usize {
        let hit = |b: &Arc<PooledBuffer<B>>| usize::from(Arc::as_ptr(b) as usize == target_id);
        match self {
            Self::StridedCopy { src, dst, .. }
            | Self::Unary { src, dst, .. }
            | Self::Softmax { src, dst, .. }
            | Self::Cast { src, dst, .. }
            | Self::CausalSoftmax { src, dst, .. } => hit(src) + hit(dst),
            Self::Reduce {
                src, dst, partial, ..
            } => hit(src) + hit(dst) + partial.as_ref().map_or(0, hit),
            Self::Binary { a, b, dst, .. } => hit(a) + hit(b) + hit(dst),
            Self::Where {
                cond, a, b, dst, ..
            } => hit(cond) + hit(a) + hit(b) + hit(dst),
            Self::Philox { dst, .. } => hit(dst),
            Self::IndexSelect {
                src, indices, dst, ..
            }
            | Self::Gather {
                src, indices, dst, ..
            }
            | Self::ScatterAdd {
                src, indices, dst, ..
            } => hit(src) + hit(indices) + hit(dst),
            Self::Bmm { a, b, c, .. }
            | Self::BmmBf16 { a, b, c, .. }
            | Self::BmmStrided { a, b, c, .. }
            | Self::BmmStridedBf16 { a, b, c, .. } => hit(a) + hit(b) + hit(c),
            Self::BmmNtBias { a, b, bias, c, .. } | Self::BmmNtBiasBf16 { a, b, bias, c, .. } => {
                hit(a) + hit(b) + hit(bias) + hit(c)
            }
            Self::BmmNtBiasGelu {
                a,
                b,
                bias,
                pre,
                act,
                ..
            }
            | Self::BmmNtBiasGeluBf16 {
                a,
                b,
                bias,
                pre,
                act,
                ..
            } => hit(a) + hit(b) + hit(bias) + hit(pre) + hit(act),
            Self::Im2Col2d { x, col, .. } => hit(x) + hit(col),
            Self::Col2Im2d { col, dx, .. } => hit(col) + hit(dx),
            Self::AdamW {
                param, grad, m, v, ..
            } => hit(param) + hit(grad) + hit(m) + hit(v),
            Self::AdamWForeach {
                table,
                params_bufs,
                grads_bufs,
                m_bufs,
                v_bufs,
                ..
            } => {
                hit(table)
                    + params_bufs.iter().map(hit).sum::<usize>()
                    + grads_bufs.iter().map(hit).sum::<usize>()
                    + m_bufs.iter().map(hit).sum::<usize>()
                    + v_bufs.iter().map(hit).sum::<usize>()
            }
            Self::RmsNormFwd { x, w, y, rstd, .. } => hit(x) + hit(w) + hit(y) + hit(rstd),
            Self::RmsNormBwdDx {
                dy, x, w, rstd, dx, ..
            } => hit(dy) + hit(x) + hit(w) + hit(rstd) + hit(dx),
            Self::RmsNormBwdDw {
                dy, x, rstd, dw, ..
            } => hit(dy) + hit(x) + hit(rstd) + hit(dw),
            Self::LayerNormFwd {
                x,
                w,
                b,
                y,
                mean,
                rstd,
                ..
            } => hit(x) + hit(w) + hit(b) + hit(y) + hit(mean) + hit(rstd),
            Self::LayerNormBwdDx {
                dy,
                x,
                w,
                mean,
                rstd,
                dx,
                ..
            } => hit(dy) + hit(x) + hit(w) + hit(mean) + hit(rstd) + hit(dx),
            Self::LayerNormBwdDwDb {
                dy,
                x,
                mean,
                rstd,
                dw,
                db,
                ..
            } => hit(dy) + hit(x) + hit(mean) + hit(rstd) + hit(dw) + hit(db),
            Self::SwiGluFwd { gate, up, out, .. } => hit(gate) + hit(up) + hit(out),
            Self::SwiGluBwd {
                dy,
                gate,
                up,
                dgate,
                dup,
                ..
            } => hit(dy) + hit(gate) + hit(up) + hit(dgate) + hit(dup),
            Self::SdpaFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdNaxFwd {
                q, k, v, o, lse, ..
            }
            | Self::SdpaBshdNaxFwdBf16 {
                q, k, v, o, lse, ..
            } => hit(q) + hit(k) + hit(v) + hit(o) + hit(lse),
            Self::SdpaBshdBwd {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                dk,
                dv,
                ..
            } => {
                hit(q)
                    + hit(k)
                    + hit(v)
                    + hit(o)
                    + hit(d_o)
                    + hit(lse)
                    + hit(dq)
                    + hit(dk)
                    + hit(dv)
            }
            Self::SdpaBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                ..
            }
            | Self::SdpaBshdNaxBwdDq {
                q,
                k,
                v,
                o,
                d_o,
                lse,
                dq,
                delta,
                ..
            } => hit(q) + hit(k) + hit(v) + hit(o) + hit(d_o) + hit(lse) + hit(dq) + hit(delta),
            Self::SdpaBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                ..
            }
            | Self::SdpaBshdNaxBwdDkv {
                q,
                k,
                v,
                d_o,
                lse,
                delta,
                dk,
                dv,
                ..
            } => hit(q) + hit(k) + hit(v) + hit(d_o) + hit(lse) + hit(delta) + hit(dk) + hit(dv),
            Self::SoftmaxBwd { dp, probs, ds, .. } => hit(dp) + hit(probs) + hit(ds),
            Self::AdaLnModFwd { x, mod_all, y, .. } => hit(x) + hit(mod_all) + hit(y),
            Self::RopeInterleavedBshd { x, cos, sin, y, .. }
            | Self::RopeHalfSplitBshd { x, cos, sin, y, .. } => {
                hit(x) + hit(cos) + hit(sin) + hit(y)
            }
            Self::GroupedConv1d { x, w, bias, y, .. }
            | Self::GroupedConv1dNax64Bf16 { x, w, bias, y, .. } => {
                hit(x) + hit(w) + hit(bias) + hit(y)
            }
            Self::AdaLnModBwdDx {
                dy, mod_all, dx, ..
            }
            | Self::GateAddBwdDx {
                dy, mod_all, dx, ..
            } => hit(dy) + hit(mod_all) + hit(dx),
            Self::AdaLnModBwdDmod {
                dy, x, d_mod_all, ..
            }
            | Self::GateAddBwdDmod {
                dy, x, d_mod_all, ..
            } => hit(dy) + hit(x) + hit(d_mod_all),
            Self::GateAddFwd {
                res,
                x,
                mod_all,
                out,
                ..
            } => hit(res) + hit(x) + hit(mod_all) + hit(out),
            Self::AffineScan1dFwd { a, u, s, .. } => hit(a) + hit(u) + hit(s),
            Self::AffineScan1dBwd {
                a,
                s,
                grad_s,
                grad_a,
                grad_u,
                ..
            } => hit(a) + hit(s) + hit(grad_s) + hit(grad_a) + hit(grad_u),
            Self::Ext(ext_op) => ext_op.count_storage_refs(target_id),
        }
    }
}
