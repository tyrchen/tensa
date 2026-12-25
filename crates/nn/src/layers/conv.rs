//! 1D/2D/3D Convolution and Transposed Convolution layers (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use tensa_autograd::{
    Conv1dConfig, Conv2dConfig, Conv3dConfig, Variable, conv_transpose1d, conv_transpose2d, conv1d,
    conv2d, conv3d,
};
use tensa_tensor::{Device, PrimBackend};

use crate::{
    error::Result,
    init,
    module::{Module, Parameter, join_prefix},
};

/// 1D convolution layer.
#[derive(Debug, Clone)]
pub struct Conv1d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, k]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv1dConfig,
}

impl<B: PrimBackend> Conv1d<B> {
    /// Creates a Kaiming-initialized [`Conv1d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_out, c_in / cfg.groups.max(1), kernel],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, L] -> [N, C_out, L_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv1d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 2D convolution layer.
#[derive(Debug, Clone)]
pub struct Conv2d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv2dConfig,
}

impl<B: PrimBackend> Conv2d<B> {
    /// Creates a Kaiming-initialized [`Conv2d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize),
        cfg: Conv2dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_out, c_in / cfg.groups.max(1), kernel.0, kernel.1],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, H, W] -> [N, C_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv2d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv2d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 3D convolution layer (Video VAE / DiT).
#[derive(Debug, Clone)]
pub struct Conv3d<B: PrimBackend> {
    /// Weight `[c_out, c_in / groups, kd, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv3dConfig,
}

impl<B: PrimBackend> Conv3d<B> {
    /// Creates a Kaiming-initialized [`Conv3d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize, usize),
        cfg: Conv3dConfig,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [
                c_out,
                c_in / cfg.groups.max(1),
                kernel.0,
                kernel.1,
                kernel.2,
            ],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
        })
    }

    /// Forward pass `[N, C_in, D, H, W] -> [N, C_out, D_out, H_out, W_out]`.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv3d(x, &self.weight.var(), b_v.as_ref(), self.cfg)?)
    }
}

impl<B: PrimBackend> Module<B> for Conv3d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 1D transposed convolution layer (Audio Vocoders).
#[derive(Debug, Clone)]
pub struct ConvTranspose1d<B: PrimBackend> {
    /// Weight `[c_in, c_out / groups, k]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv1dConfig,
    /// Output padding.
    pub output_padding: usize,
}

impl<B: PrimBackend> ConvTranspose1d<B> {
    /// Creates a Kaiming-initialized [`ConvTranspose1d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        cfg: Conv1dConfig,
        output_padding: usize,
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_in, c_out / cfg.groups.max(1), kernel],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
            output_padding,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv_transpose1d(
            x,
            &self.weight.var(),
            b_v.as_ref(),
            self.cfg,
            self.output_padding,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for ConvTranspose1d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}

/// 2D transposed convolution layer (UNet / VAE / GAN decoders).
#[derive(Debug, Clone)]
pub struct ConvTranspose2d<B: PrimBackend> {
    /// Weight `[c_in, c_out / groups, kh, kw]`.
    pub weight: Parameter<B>,
    /// Optional bias `[c_out]`.
    pub bias: Option<Parameter<B>>,
    /// Stride, padding, dilation, groups.
    pub cfg: Conv2dConfig,
    /// Output padding `(op_h, op_w)`.
    pub output_padding: (usize, usize),
}

impl<B: PrimBackend> ConvTranspose2d<B> {
    /// Creates a Kaiming-initialized [`ConvTranspose2d`] layer.
    ///
    /// # Errors
    /// Propagates allocation/RNG errors.
    pub fn new(
        dev: &Device<B>,
        c_in: usize,
        c_out: usize,
        kernel: (usize, usize),
        cfg: Conv2dConfig,
        output_padding: (usize, usize),
        use_bias: bool,
    ) -> Result<Self> {
        let w = init::kaiming_uniform(
            dev,
            [c_in, c_out / cfg.groups.max(1), kernel.0, kernel.1],
            5.0_f32.sqrt(),
        )?;
        let bias = if use_bias {
            Some(Parameter::new(init::zeros(dev, [c_out])?))
        } else {
            None
        };
        Ok(Self {
            weight: Parameter::new(w),
            bias,
            cfg,
            output_padding,
        })
    }

    /// Forward pass.
    ///
    /// # Errors
    /// Propagates shape/execution errors.
    pub fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let b_v = self.bias.as_ref().map(Parameter::var);
        Ok(conv_transpose2d(
            x,
            &self.weight.var(),
            b_v.as_ref(),
            self.cfg,
            self.output_padding,
        )?)
    }
}

impl<B: PrimBackend> Module<B> for ConvTranspose2d<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        out.insert(join_prefix(prefix, "weight"), self.weight.clone());
        if let Some(ref b) = self.bias {
            out.insert(join_prefix(prefix, "bias"), b.clone());
        }
    }
}
