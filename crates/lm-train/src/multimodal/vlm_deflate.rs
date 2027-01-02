//! Zero-dependency, decompression-bomb-safe RFC 1950/1951 zlib/DEFLATE decoder for PNG images.
#![forbid(unsafe_code)]

use crate::error::{LmTrainError, Result};

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u32) -> Result<()> {
        while self.bit_cnt < n {
            let Some(&b) = self.data.get(self.byte_pos) else {
                return Err(LmTrainError::InvalidInput(
                    "unexpected EOF in deflate stream".to_owned(),
                ));
            };
            self.byte_pos += 1;
            self.bit_buf |= u64::from(b) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bit_buf & ((1_u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt % 8;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_u8_aligned(&mut self) -> Result<u8> {
        if self.bit_cnt >= 8 {
            let v = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            Ok(v)
        } else {
            let Some(&b) = self.data.get(self.byte_pos) else {
                return Err(LmTrainError::InvalidInput(
                    "unexpected EOF in stored deflate block".to_owned(),
                ));
            };
            self.byte_pos += 1;
            Ok(b)
        }
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0_u16; 16];
        for &l in lengths {
            if usize::from(l) >= counts.len() {
                return Err(LmTrainError::InvalidInput(
                    "invalid deflate huffman code length".to_owned(),
                ));
            }
            if l > 0 {
                counts[usize::from(l)] += 1;
            }
        }
        let mut offsets = [0_usize; 16];
        let mut total = 0_usize;
        for bits in 1..16 {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }
        let mut symbols = vec![0_u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let b = usize::from(l);
                symbols[offsets[b]] = sym as u16;
                offsets[b] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                let sym_idx = (index + (code - first)) as usize;
                return self.symbols.get(sym_idx).copied().ok_or_else(|| {
                    LmTrainError::InvalidInput("deflate huffman symbol out of bounds".to_owned())
                });
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(LmTrainError::InvalidInput(
            "invalid deflate huffman code".to_owned(),
        ))
    }
}

pub(super) fn zlib_inflate(src: &[u8], max_out: usize) -> Result<Vec<u8>> {
    if src.len() < 6 {
        return Err(LmTrainError::InvalidInput(
            "zlib stream too short".to_owned(),
        ));
    }
    let cmf = src[0];
    let flg = src[1];
    if (cmf & 0x0F) != 8 || !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31) {
        return Err(LmTrainError::InvalidInput("invalid zlib header".to_owned()));
    }
    if (flg & 0x20) != 0 {
        return Err(LmTrainError::InvalidInput(
            "preset zlib dictionary not supported in PNG".to_owned(),
        ));
    }

    let mut br = BitReader::new(&src[2..]);
    let mut out = Vec::with_capacity(max_out.min(1024 * 1024));
    let len_base: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    let len_extra: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    let dist_base: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    let dist_extra: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    let cl_order: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let lo = br.read_u8_aligned()?;
                let hi = br.read_u8_aligned()?;
                let nlo = br.read_u8_aligned()?;
                let nhi = br.read_u8_aligned()?;
                let len = u16::from_le_bytes([lo, hi]);
                let nlen = u16::from_le_bytes([nlo, nhi]);
                if len != !nlen {
                    return Err(LmTrainError::InvalidInput(
                        "corrupt deflate stored block length".to_owned(),
                    ));
                }
                if out.len().saturating_add(usize::from(len)) > max_out {
                    return Err(LmTrainError::InvalidInput(
                        "deflate output exceeds decompression bomb limit".to_owned(),
                    ));
                }
                for _ in 0..len {
                    out.push(br.read_u8_aligned()?);
                }
            }
            1 | 2 => {
                let (litlen_tbl, dist_tbl) = if btype == 1 {
                    let mut ll = [0_u8; 288];
                    ll[..144].fill(8);
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    ll[280..288].fill(8);
                    let dl = [5_u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0_u8; 19];
                    for i in 0..hclen {
                        cl_lens[cl_order[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::from_lengths(&cl_lens)?;
                    let total_codes = hlit + hdist;
                    let mut lens = Vec::with_capacity(total_codes);
                    while lens.len() < total_codes {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or_else(|| {
                                    LmTrainError::InvalidInput(
                                        "deflate repeat with no previous length".to_owned(),
                                    )
                                })?;
                                let rep = br.read_bits(2)? as usize + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => {
                                return Err(LmTrainError::InvalidInput(
                                    "invalid deflate code length symbol".to_owned(),
                                ));
                            }
                        }
                    }
                    if lens.len() != total_codes {
                        return Err(LmTrainError::InvalidInput(
                            "deflate dynamic huffman table overflow".to_owned(),
                        ));
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };

                loop {
                    let sym = litlen_tbl.decode(&mut br)?;
                    match sym {
                        0..=255 => {
                            if out.len() >= max_out {
                                return Err(LmTrainError::InvalidInput(
                                    "deflate output exceeds decompression bomb limit".to_owned(),
                                ));
                            }
                            out.push(sym as u8);
                        }
                        256 => break,
                        257..=285 => {
                            let idx = usize::from(sym - 257);
                            let length = len_base[idx] + br.read_bits(len_extra[idx])? as usize;
                            let dsym = usize::from(dist_tbl.decode(&mut br)?);
                            if dsym >= dist_base.len() {
                                return Err(LmTrainError::InvalidInput(
                                    "invalid deflate distance symbol".to_owned(),
                                ));
                            }
                            let dist = dist_base[dsym] + br.read_bits(dist_extra[dsym])? as usize;
                            if dist == 0 || dist > out.len() {
                                return Err(LmTrainError::InvalidInput(
                                    "invalid deflate back-reference distance".to_owned(),
                                ));
                            }
                            if out.len().saturating_add(length) > max_out {
                                return Err(LmTrainError::InvalidInput(
                                    "deflate output exceeds decompression bomb limit".to_owned(),
                                ));
                            }
                            for _ in 0..length {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                        _ => {
                            return Err(LmTrainError::InvalidInput(
                                "invalid deflate literal/length symbol".to_owned(),
                            ));
                        }
                    }
                }
            }
            _ => {
                return Err(LmTrainError::InvalidInput(
                    "invalid deflate block type 3".to_owned(),
                ));
            }
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}
