//! The decoding process around the slices: NAL unit handling, picture order
//! counts (clause 8.2.1), reference picture lists (clause 8.2.4), reference
//! marking (clause 8.2.5) and the output order of decoded pictures.

use std::collections::HashMap;
use std::sync::Arc;

use crate::bitreader::unescape_rbsp;
use crate::deblock::deblock;
use crate::error::{H264Error, Res, malformed, unsupported};
use crate::params::{Pps, Sps};
use crate::picture::{Frame, MbInfo, MbMotion, Planes, RefPic, SliceParams, Structure};
use crate::slice::{Mmco, SliceHeader, SliceType};
use crate::slice_data::{Coeffs, SliceDecoder, SliceTools};
use crate::transform::{LevelScale4, LevelScale8, level_scale4, level_scale8};

/// A decoded picture, cropped to its display size, in output order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedPicture {
    pub width: u32,
    pub height: u32,
    /// The sample bit depth of every plane, 8 to 10.
    pub bit_depth: u32,
    /// Y, Cb and Cr planes, tightly packed; chroma is `width.div_ceil(2)`
    /// wide and `height.div_ceil(2)` (4:2:0) or `height` (4:2:2) high. 8-bit
    /// samples take one byte each; deeper samples take two, little-endian
    /// (FFmpeg's `yuv420p10le` and `yuv422p10le` layouts). A monochrome
    /// (4:0:0) picture has 4:2:0 planes with neutral (mid-gray) chroma, so it
    /// converts to gray.
    pub planes: [Vec<u8>; 3],
    /// The planes' chroma format: 1 for 4:2:0 (and 4:0:0, stored as 4:2:0
    /// gray), 2 for 4:2:2.
    pub chroma_format_idc: u8,
    /// `PicOrderCnt` of the picture within its coded video sequence.
    pub poc: i32,
    /// Whether the VUI signals full-range samples.
    pub full_range: bool,
    /// The VUI `matrix_coefficients`, when signaled.
    pub matrix_coefficients: Option<u8>,
}

/// A frame store of the decoded picture buffer: a decoded frame, or the one
/// or two fields decoded into it.
#[derive(Debug)]
struct StoredPic {
    id: i32,
    frame: Arc<Frame>,
    motion: Arc<Vec<MbMotion>>,
    /// The POCs of the top and bottom fields (both for a frame).
    field_poc: [i32; 2],
    /// The fields decoded so far, as [`Structure`] bits.
    fields: u8,
    /// The fields were decoded as field pictures.
    field_picture: bool,
    frame_num: u32,
    /// The fields marked used for reference, as [`Structure`] bits.
    reference: u8,
    /// `LongTermFrameIdx` when the reference fields are long-term ones.
    long_idx: Option<u32>,
    needed_for_output: bool,
    /// A first field that its second field may still join; it is not output
    /// until then.
    open: bool,
    /// Increases at every IDR picture and memory_management_control_operation
    /// 5, so output order sorts across POC resets.
    epoch: u64,
    sps_id: u32,
}

impl StoredPic {
    /// `PicOrderCnt` of the frame: the lower POC of its decoded fields.
    fn poc(&self) -> i32 {
        match self.fields {
            1 => self.field_poc[0],
            2 => self.field_poc[1],
            _ => self.field_poc[0].min(self.field_poc[1]),
        }
    }

    /// Whether the fields in `mask` include a short-term reference field.
    fn is_short(&self, mask: u8) -> bool {
        self.reference & mask != 0 && self.long_idx.is_none()
    }

    fn is_long(&self, mask: u8) -> bool {
        self.reference & mask != 0 && self.long_idx.is_some()
    }

    fn is_ref(&self) -> bool {
        self.reference != 0
    }

    /// The frame or one of its fields as a reference list entry.
    fn entry(&self, structure: Structure) -> RefPic {
        let poc = match structure {
            Structure::Frame => self.poc(),
            field => self.field_poc[field.parity()],
        };
        RefPic {
            id: self.id * 4 + structure as i32,
            structure,
            poc,
            field_poc: self.field_poc,
            long_term: self.long_idx.is_some(),
            frame: self.frame.clone(),
            motion: self.motion.clone(),
            field_picture: self.field_picture,
        }
    }
}

struct Current {
    hdr: SliceHeader,
    sps: Sps,
    structure: Structure,
    frame: Frame,
    mbs: Vec<MbInfo>,
    motion: Vec<MbMotion>,
    slices: Vec<SliceParams>,
    /// `PicOrderCnt` of the frame or field, and of the frame's two fields.
    poc: i32,
    field_poc: [i32; 2],
    /// The frame store the picture decodes into.
    id: i32,
    /// A second field, decoded into its first field's frame store.
    second_field: bool,
    scale4: Box<[LevelScale4; 6]>,
    scale8: Box<[LevelScale8; 2]>,
    scaling_pps: Vec<u8>,
}

/// An H.264 decoder for 8-bit 4:2:0 Constrained Baseline, Main and High
/// streams and 8-bit monochrome (4:0:0) High streams, frame-coded or
/// interlaced.
pub struct H264Decoder {
    sps: HashMap<u32, Sps>,
    pps: HashMap<u32, Vec<u8>>,
    dpb: Vec<StoredPic>,
    current: Option<Current>,
    output: Vec<DecodedPicture>,
    next_id: i32,
    epoch: u64,
    /// Whether a picture has been decoded since the last reset, which the
    /// POC and frame_num gap processes need a predecessor for.
    started: bool,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: u32,
    prev_ref_frame_num: u32,
    max_long_term_idx: Option<u32>,
    max_pixels: u64,
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Decoder {
    pub fn new() -> Self {
        Self {
            sps: HashMap::new(),
            pps: HashMap::new(),
            dpb: Vec::new(),
            current: None,
            output: Vec::new(),
            next_id: 0,
            epoch: 0,
            started: false,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num_offset: 0,
            prev_frame_num: 0,
            prev_ref_frame_num: 0,
            max_long_term_idx: None,
            max_pixels: u64::MAX,
        }
    }

    /// Refuses streams whose coded pictures exceed `pixels` luma samples.
    pub fn set_max_pixels(&mut self, pixels: u64) {
        self.max_pixels = pixels;
    }

    /// Forgets every picture, keeping the parameter sets.
    pub fn reset(&mut self) {
        self.dpb.clear();
        self.current = None;
        self.output.clear();
        self.started = false;
        self.max_long_term_idx = None;
    }

    /// Decodes one NAL unit (without a start code or length prefix).
    pub fn decode_nal(&mut self, nal: &[u8]) -> Result<(), H264Error> {
        let Some(&header) = nal.first() else {
            return Ok(());
        };
        if header & 0x80 != 0 {
            return Err(malformed("forbidden_zero_bit is set"));
        }
        let nal_ref_idc = (header >> 5) & 3;
        let nal_unit_type = header & 0x1F;
        match nal_unit_type {
            1 | 5 => {
                let rbsp = unescape_rbsp(&nal[1..]);
                self.slice(&rbsp, nal_unit_type, nal_ref_idc)
            }
            2..=4 => Err(unsupported(
                "slice data partitioning (Extended profile) is not supported",
            )),
            7 => {
                let rbsp = unescape_rbsp(&nal[1..]);
                let sps = Sps::parse(&rbsp)?;
                self.sps.insert(sps.id, sps);
                Ok(())
            }
            8 => {
                let rbsp = unescape_rbsp(&nal[1..]);
                // Validated now so a bad PPS fails where it is sent; parsed
                // again against its SPS when a picture activates it.
                let pps = Pps::parse(&rbsp, |id| self.sps.get(&id))?;
                self.pps.insert(pps.id, rbsp);
                Ok(())
            }
            10 | 11 => self.finish_picture(),
            _ => Ok(()),
        }
    }

    /// Ends the current access unit: its picture is finished and becomes
    /// available for reference and output.
    pub fn end_access_unit(&mut self) -> Result<(), H264Error> {
        self.finish_picture()
    }

    /// Finishes the current picture and outputs every remaining picture.
    pub fn flush(&mut self) -> Result<(), H264Error> {
        self.finish_picture()?;
        // A trailing first field is output on its own.
        for pic in &mut self.dpb {
            pic.open = false;
        }
        while self.bump() {}
        self.dpb.retain(|p| p.is_ref());
        Ok(())
    }

    /// Takes the pictures output so far, in output order.
    pub fn take_output(&mut self) -> Vec<DecodedPicture> {
        std::mem::take(&mut self.output)
    }

    fn slice(&mut self, rbsp: &[u8], nal_unit_type: u8, nal_ref_idc: u8) -> Res<()> {
        let pps_id = SliceHeader::peek_pps_id(rbsp)?;
        let pps_rbsp = self
            .pps
            .get(&pps_id)
            .ok_or_else(|| malformed(format!("slice references missing PPS {pps_id}")))?
            .clone();
        let pps = Pps::parse(&pps_rbsp, |id| self.sps.get(&id))?;
        let sps = self.sps[&pps.sps_id].clone();
        let hdr = SliceHeader::parse(rbsp, nal_unit_type, nal_ref_idc, &sps, &pps)?;
        if hdr.redundant_pic_cnt > 0 {
            return Ok(());
        }
        if let Some(current) = &self.current {
            let prev = &current.hdr;
            // Clause 7.4.1.2.4: first VCL NAL unit of a new primary coded picture.
            let structure_changed =
                hdr.field_pic != prev.field_pic || hdr.bottom_field != prev.bottom_field;
            let header_changed = hdr.frame_num != prev.frame_num
                || hdr.pps_id != prev.pps_id
                || structure_changed
                || (hdr.nal_ref_idc == 0) != (prev.nal_ref_idc == 0);
            let idr_changed = hdr.is_idr() != prev.is_idr()
                || (hdr.is_idr() && hdr.idr_pic_id != prev.idr_pic_id);
            let poc_changed = hdr.poc_lsb != prev.poc_lsb
                || hdr.delta_poc_bottom != prev.delta_poc_bottom
                || hdr.delta_poc != prev.delta_poc;
            if hdr.first_mb == 0 || header_changed || idr_changed || poc_changed {
                self.finish_picture()?;
            }
        }
        if self.current.is_none() {
            self.start_picture(&hdr, &sps, &pps, &pps_rbsp)?;
        }
        self.decode_slice(rbsp, hdr, &pps)
    }

    /// The structure of the picture a slice header belongs to.
    fn structure(hdr: &SliceHeader) -> Structure {
        if !hdr.field_pic {
            Structure::Frame
        } else if hdr.bottom_field {
            Structure::Bottom
        } else {
            Structure::Top
        }
    }

    fn start_picture(
        &mut self,
        hdr: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
        pps_rbsp: &[u8],
    ) -> Res<()> {
        let pixels = u64::from(sps.coded_width()) * u64::from(sps.coded_height());
        if pixels > self.max_pixels {
            return Err(H264Error::ResourceLimit(format!(
                "{}x{} pictures exceed the decoder's limits",
                sps.coded_width(),
                sps.coded_height()
            )));
        }
        if !self.started && !hdr.is_idr() && hdr.slice_type != SliceType::I {
            return Err(malformed("decoding must start at an IDR or I picture"));
        }
        let structure = Self::structure(hdr);
        // A field of the other parity with the same frame_num, and the same
        // reference use, completes the first field before it.
        let pair = self.dpb.iter().position(|p| {
            let other_parity = structure.is_field() && p.fields == (structure as u8 ^ 3);
            let same_frame = p.frame_num == hdr.frame_num && p.sps_id == sps.id;
            let same_reference_use = (p.reference != 0) == (hdr.nal_ref_idc != 0);
            p.open && other_parity && same_frame && same_reference_use
        });
        // An unpaired first field stays for reference but is not output.
        for pic in &mut self.dpb {
            if pic.open && pair.is_none() {
                pic.open = false;
                pic.needed_for_output = false;
            }
        }
        self.dpb
            .retain(|p| p.is_ref() || p.needed_for_output || p.open);
        let pair = self.dpb.iter().position(|p| p.open);
        let width = sps.coded_width() as usize;
        let height = sps.coded_height() as usize;
        let mb_count = (sps.width_mbs * sps.height_mbs) as usize;
        let (id, frame, motion, second_field) = match pair {
            Some(index) => {
                let first = &self.dpb[index];
                (
                    first.id,
                    (*first.frame).clone(),
                    (*first.motion).clone(),
                    true,
                )
            }
            None => {
                if hdr.is_idr() {
                    // An IDR picture outputs everything before it first.
                    while self.bump() {}
                    for pic in &mut self.dpb {
                        pic.reference = 0;
                        pic.long_idx = None;
                    }
                    self.dpb.retain(|p| p.needed_for_output);
                    self.epoch += 1;
                    self.prev_ref_frame_num = 0;
                    self.max_long_term_idx = None;
                } else if self.started {
                    self.fill_frame_num_gap(hdr, sps)?;
                }
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1) & 0x1FFF_FFFF;
                (
                    id,
                    Frame::new(width, height, [sps.bit_depth; 2], sps.chroma_format_idc),
                    vec![MbMotion::default(); mb_count],
                    false,
                )
            }
        };
        let (poc, field_poc) = self.picture_order_count(hdr, sps, structure);
        let field_poc = match pair {
            Some(index) => {
                let mut pocs = self.dpb[index].field_poc;
                pocs[structure.parity()] = field_poc[structure.parity()];
                pocs
            }
            None => field_poc,
        };
        let scale4 = Box::new(std::array::from_fn(|i| level_scale4(&pps.scaling.list4[i])));
        let scale8 = Box::new(std::array::from_fn(|i| level_scale8(&pps.scaling.list8[i])));
        self.current = Some(Current {
            hdr: hdr.clone(),
            sps: sps.clone(),
            structure,
            frame,
            mbs: vec![MbInfo::default(); mb_count],
            motion,
            slices: Vec::new(),
            poc,
            field_poc,
            id,
            second_field,
            scale4,
            scale8,
            scaling_pps: pps_rbsp.to_vec(),
        });
        self.started = true;
        Ok(())
    }

    /// PicOrderCnt of the current frame or field (8.2.1) and its field POCs;
    /// also updates the state the next picture's derivation needs.
    fn picture_order_count(
        &mut self,
        hdr: &SliceHeader,
        sps: &Sps,
        structure: Structure,
    ) -> (i32, [i32; 2]) {
        let max_frame_num = sps.max_frame_num() as i32;
        let (top, bottom);
        match sps.poc_type {
            0 => {
                if hdr.is_idr() {
                    self.prev_poc_msb = 0;
                    self.prev_poc_lsb = 0;
                }
                let max_lsb = 1i32 << sps.log2_max_poc_lsb;
                let lsb = hdr.poc_lsb as i32;
                let msb = if lsb < self.prev_poc_lsb && self.prev_poc_lsb - lsb >= max_lsb / 2 {
                    self.prev_poc_msb + max_lsb
                } else if lsb > self.prev_poc_lsb && lsb - self.prev_poc_lsb > max_lsb / 2 {
                    self.prev_poc_msb - max_lsb
                } else {
                    self.prev_poc_msb
                };
                top = msb + lsb;
                // A bottom field's own lsb is its POC.
                bottom = if structure == Structure::Frame {
                    top + hdr.delta_poc_bottom
                } else {
                    top
                };
                if hdr.nal_ref_idc != 0 {
                    self.prev_poc_msb = msb;
                    self.prev_poc_lsb = lsb;
                }
            }
            _ => {
                let frame_num_offset = if hdr.is_idr() {
                    0
                } else if self.prev_frame_num > hdr.frame_num {
                    self.prev_frame_num_offset + max_frame_num
                } else {
                    self.prev_frame_num_offset
                };
                if sps.poc_type == 1 {
                    let cycle = sps.offset_for_ref_frame.len() as i32;
                    let mut abs_frame_num = if cycle != 0 {
                        frame_num_offset + hdr.frame_num as i32
                    } else {
                        0
                    };
                    if hdr.nal_ref_idc == 0 && abs_frame_num > 0 {
                        abs_frame_num -= 1;
                    }
                    let mut expected = 0i32;
                    if abs_frame_num > 0 {
                        let delta_per_cycle: i32 = sps.offset_for_ref_frame.iter().sum();
                        let cycle_count = (abs_frame_num - 1) / cycle;
                        let in_cycle = ((abs_frame_num - 1) % cycle) as usize;
                        expected = cycle_count.wrapping_mul(delta_per_cycle);
                        for offset in &sps.offset_for_ref_frame[..=in_cycle] {
                            expected = expected.wrapping_add(*offset);
                        }
                    }
                    if hdr.nal_ref_idc == 0 {
                        expected += sps.offset_for_non_ref_pic;
                    }
                    match structure {
                        Structure::Frame => {
                            top = expected + hdr.delta_poc[0];
                            bottom = top + sps.offset_for_top_to_bottom_field + hdr.delta_poc[1];
                        }
                        Structure::Top => {
                            top = expected + hdr.delta_poc[0];
                            bottom = top;
                        }
                        Structure::Bottom => {
                            bottom =
                                expected + sps.offset_for_top_to_bottom_field + hdr.delta_poc[0];
                            top = bottom;
                        }
                    }
                } else {
                    let temp = if hdr.is_idr() {
                        0
                    } else if hdr.nal_ref_idc == 0 {
                        2 * (frame_num_offset + hdr.frame_num as i32) - 1
                    } else {
                        2 * (frame_num_offset + hdr.frame_num as i32)
                    };
                    top = temp;
                    bottom = temp;
                }
                self.prev_frame_num_offset = frame_num_offset;
            }
        }
        self.prev_frame_num = hdr.frame_num;
        let poc = match structure {
            Structure::Frame => top.min(bottom),
            Structure::Top => top,
            Structure::Bottom => bottom,
        };
        (poc, [top, bottom])
    }

    /// The decoding process for gaps in frame_num (8.2.5.2).
    fn fill_frame_num_gap(&mut self, hdr: &SliceHeader, sps: &Sps) -> Res<()> {
        let max = sps.max_frame_num();
        if hdr.frame_num == self.prev_ref_frame_num
            || hdr.frame_num == (self.prev_ref_frame_num + 1) % max
        {
            return Ok(());
        }
        let Some(source) = self
            .dpb
            .iter()
            .filter(|p| p.is_ref())
            .max_by_key(|p| p.id)
            .map(|p| (p.frame.clone(), p.motion.clone()))
        else {
            return Ok(());
        };
        let mut frame_num = (self.prev_ref_frame_num + 1) % max;
        let mut count = 0;
        while frame_num != hdr.frame_num {
            count += 1;
            if count > 16 + sps.max_num_ref_frames {
                // Only the last max_num_ref_frames of a long gap survive the
                // sliding window anyway.
                frame_num = (hdr.frame_num + max - 1) % max;
            }
            self.sliding_window(sps, frame_num);
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1) & 0x1FFF_FFFF;
            self.dpb.push(StoredPic {
                id,
                frame: source.0.clone(),
                motion: Arc::new(vec![MbMotion::default(); source.1.len()]),
                field_poc: [0, 0],
                fields: 3,
                field_picture: false,
                frame_num,
                reference: 3,
                long_idx: None,
                needed_for_output: false,
                open: false,
                epoch: self.epoch,
                sps_id: sps.id,
            });
            self.prev_ref_frame_num = frame_num;
            self.prev_frame_num = frame_num;
            frame_num = (frame_num + 1) % max;
        }
        self.make_room(sps);
        Ok(())
    }

    fn frame_num_wrap(pic_frame_num: u32, current: u32, max: u32) -> i32 {
        if pic_frame_num > current {
            pic_frame_num as i32 - max as i32
        } else {
            pic_frame_num as i32
        }
    }

    /// The sliding window marking (8.2.5.3) before adding a short-term
    /// picture with `frame_num`.
    fn sliding_window(&mut self, sps: &Sps, frame_num: u32) {
        let max = sps.max_frame_num();
        let refs = self.dpb.iter().filter(|p| p.is_ref()).count();
        if refs as u32 >= sps.max_num_ref_frames.max(1) {
            if let Some(oldest) = self
                .dpb
                .iter_mut()
                .filter(|p| p.is_short(3))
                .min_by_key(|p| Self::frame_num_wrap(p.frame_num, frame_num, max))
            {
                oldest.reference = 0;
            }
        }
    }

    fn decode_slice(&mut self, rbsp: &[u8], hdr: SliceHeader, pps: &Pps) -> Res<()> {
        let current = self.current.as_mut().expect("a picture is being decoded");
        let sps = current.sps.clone();
        if current.scaling_pps != self.pps[&hdr.pps_id] {
            *current.scale4 = std::array::from_fn(|i| level_scale4(&pps.scaling.list4[i]));
            *current.scale8 = std::array::from_fn(|i| level_scale8(&pps.scaling.list8[i]));
            current.scaling_pps = self.pps[&hdr.pps_id].clone();
        }
        let lists = self.ref_lists(&hdr, &sps)?;
        // An MBAFF frame's field macroblocks use each frame entry's field of
        // their own parity, then the other one (8.4.2.1).
        let field_refs: [[Vec<RefPic>; 2]; 2] = if hdr.mbaff {
            std::array::from_fn(|parity| {
                std::array::from_fn(|list| {
                    lists[list]
                        .iter()
                        .flat_map(|r| [r.field(parity), r.field(1 - parity)])
                        .collect()
                })
            })
        } else {
            Default::default()
        };
        let current = self.current.as_mut().expect("a picture is being decoded");
        let tools = slice_tools(
            &hdr,
            pps,
            &lists,
            &field_refs,
            current.poc,
            current.field_poc,
        );
        current.slices.push(SliceParams {
            disable_deblocking_filter_idc: hdr.disable_deblocking_filter_idc,
            alpha_offset: hdr.alpha_offset,
            beta_offset: hdr.beta_offset,
            chroma_qp_offset: [
                pps.chroma_qp_index_offset,
                pps.second_chroma_qp_index_offset,
            ],
            chroma_planes: if sps.monochrome { 0 } else { 2 },
        });
        let slice_num = current.slices.len() as u32;
        let mut decoder = SliceDecoder {
            sps: &sps,
            pps,
            hdr: &hdr,
            slice_num,
            width_mbs: sps.width_mbs as usize,
            height_mbs: sps.height_mbs as usize,
            frame: &mut current.frame,
            mbs: &mut current.mbs,
            motion: &mut current.motion,
            refs: &lists,
            field_refs: &field_refs,
            structure: current.structure,
            scale4: &current.scale4,
            scale8: &current.scale8,
            tools,
            mb_addr: 0,
            mb_x: 0,
            mb_y: 0,
            mb_field: false,
            qp: 0,
            prev_qp_delta_nonzero: false,
            coeffs: Coeffs::new(),
            pcm: [0; 512],
        };
        decoder.decode(rbsp)
    }

    /// The initial reference lists of a slice (8.2.4.2), before
    /// modification, unsized.
    fn initial_lists(&self, hdr: &SliceHeader, sps: &Sps) -> [Vec<RefPic>; 2] {
        let current = self.current.as_ref().expect("a picture is being decoded");
        let structure = current.structure;
        let max = sps.max_frame_num();
        let cur_poc = current.poc;
        // Frames need both fields marked; fields any (8.2.4.2.2, 8.2.4.2.5).
        let candidate = |p: &&StoredPic| match structure {
            Structure::Frame => p.reference == 3 && !p.open,
            _ => p.is_ref() && (!p.open || p.id == current.id),
        };
        let mut short: Vec<&StoredPic> = self
            .dpb
            .iter()
            .filter(candidate)
            .filter(|p| p.long_idx.is_none())
            .collect();
        let mut long: Vec<&StoredPic> = self
            .dpb
            .iter()
            .filter(candidate)
            .filter(|p| p.long_idx.is_some())
            .collect();
        long.sort_by_key(|p| p.long_idx);
        let ordered: [Vec<&StoredPic>; 2] = if hdr.slice_type == SliceType::P {
            short.sort_by_key(|p| {
                std::cmp::Reverse(Self::frame_num_wrap(p.frame_num, hdr.frame_num, max))
            });
            [short, Vec::new()]
        } else {
            let mut before: Vec<&StoredPic> = short
                .iter()
                .copied()
                .filter(|p| p.poc() <= cur_poc)
                .collect();
            let mut after: Vec<&StoredPic> = short
                .iter()
                .copied()
                .filter(|p| p.poc() > cur_poc)
                .collect();
            before.sort_by_key(|p| std::cmp::Reverse(p.poc()));
            after.sort_by_key(|p| p.poc());
            [
                before.iter().chain(after.iter()).copied().collect(),
                after.iter().chain(before.iter()).copied().collect(),
            ]
        };
        let lists = if hdr.slice_type == SliceType::P { 1 } else { 2 };
        let mut result: [Vec<RefPic>; 2] = [Vec::new(), Vec::new()];
        for list in 0..lists {
            match structure {
                Structure::Frame => {
                    result[list] = ordered[list]
                        .iter()
                        .chain(long.iter())
                        .map(|p| p.entry(Structure::Frame))
                        .collect();
                }
                field => {
                    result[list] = alternate_fields(&ordered[list], field);
                    result[list].extend(alternate_fields(&long, field));
                }
            }
        }
        if result[1].len() > 1
            && result[0]
                .iter()
                .map(|p| p.id)
                .eq(result[1].iter().map(|p| p.id))
        {
            result[1].swap(0, 1);
        }
        result
    }

    /// The reference picture lists of a slice (8.2.4), modified and sized to
    /// its active reference counts.
    fn ref_lists(&self, hdr: &SliceHeader, sps: &Sps) -> Res<[Vec<RefPic>; 2]> {
        if hdr.slice_type == SliceType::I {
            return Ok([Vec::new(), Vec::new()]);
        }
        let current = self.current.as_ref().expect("a picture is being decoded");
        let structure = current.structure;
        let initial = self.initial_lists(hdr, sps);
        let field = structure.is_field();
        let max_pic_num = sps.max_frame_num() << u32::from(field);
        let curr_pic_num = if field {
            2 * hdr.frame_num + 1
        } else {
            hdr.frame_num
        };
        // The structure a picture number names: the current parity for odd
        // field numbers, the other one for even.
        let named = |num: u32| -> (u32, Structure) {
            if !field {
                (num, Structure::Frame)
            } else if num & 1 == 1 {
                (num >> 1, structure)
            } else {
                (num >> 1, Structure::field(1 - structure.parity()))
            }
        };
        let mut result: [Vec<RefPic>; 2] = [Vec::new(), Vec::new()];
        for list in 0..2 {
            let active = hdr.num_ref_idx_active[list] as usize;
            if active == 0 {
                continue;
            }
            let mut entries: Vec<Option<RefPic>> =
                initial[list].iter().cloned().map(Some).collect();
            entries.resize(active.max(entries.len()), None);
            entries.truncate(active);
            // Modification (8.2.4.3).
            let mut pred = curr_pic_num as i64;
            for (index, &(idc, value)) in hdr.ref_list_modification[list].iter().enumerate() {
                if index >= active {
                    break;
                }
                let target: Option<RefPic> = if idc < 2 {
                    let diff = i64::from(value) + 1;
                    let max = i64::from(max_pic_num);
                    if diff > max {
                        return Err(malformed("abs_diff_pic_num_minus1 is out of range"));
                    }
                    pred = if idc == 0 { pred - diff } else { pred + diff };
                    pred = pred.rem_euclid(max);
                    let (frame_num, pic_structure) = named(pred as u32);
                    self.dpb
                        .iter()
                        .find(|p| {
                            p.frame_num == frame_num
                                && p.is_short(pic_structure as u8)
                                && (!p.open || p.id == current.id)
                                && (field || p.reference == 3)
                        })
                        .map(|p| p.entry(pic_structure))
                } else {
                    let (idx, pic_structure) = named(value);
                    self.dpb
                        .iter()
                        .find(|p| {
                            p.long_idx == Some(idx)
                                && p.is_long(pic_structure as u8)
                                && (field || p.reference == 3)
                        })
                        .map(|p| p.entry(pic_structure))
                };
                let Some(target) = target else {
                    return Err(malformed(
                        "reference list modification names a missing picture",
                    ));
                };
                let target_id = target.id;
                entries.insert(index, Some(target));
                let mut k = index + 1;
                while k < entries.len() {
                    if entries[k].as_ref().is_some_and(|p| p.id == target_id) {
                        entries.remove(k);
                    } else {
                        k += 1;
                    }
                }
                entries.truncate(active);
            }
            // Entries no picture fills are concealed with the first one.
            let fallback = entries.iter().flatten().next().cloned();
            for entry in entries {
                if let Some(pic) = entry.or_else(|| fallback.clone()) {
                    result[list].push(pic);
                }
            }
            if result[list].is_empty() {
                return Err(malformed("inter slice has no reference pictures"));
            }
        }
        Ok(result)
    }

    fn finish_picture(&mut self) -> Res<()> {
        let Some(mut current) = self.current.take() else {
            return Ok(());
        };
        let sps = current.sps.clone();
        let structure = current.structure;
        deblock(
            &mut current.frame,
            &current.mbs,
            &current.motion,
            &current.slices,
            sps.width_mbs as usize,
            sps.height_mbs as usize,
            structure,
            current.hdr.mbaff,
        );
        let hdr = current.hdr.clone();
        let bits = structure as u8;
        let mmco5 = hdr.has_mmco5();
        let existing = current
            .second_field
            .then(|| self.dpb.iter().position(|p| p.id == current.id))
            .flatten();
        let mut long_idx = existing.and_then(|i| self.dpb[i].long_idx);
        if hdr.nal_ref_idc != 0 {
            if hdr.is_idr() {
                if hdr.long_term_reference {
                    long_idx = Some(0);
                    self.max_long_term_idx = Some(0);
                }
            } else if let Some(ops) = &hdr.mmcos {
                if let Some(idx) = self.apply_mmcos(ops, &hdr, &sps, structure, current.id)? {
                    long_idx = Some(idx);
                }
            } else if !existing.is_some_and(|i| self.dpb[i].is_ref()) {
                // The second field of a reference frame joins its first.
                self.sliding_window(&sps, hdr.frame_num);
            }
        }
        let mut field_poc = current.field_poc;
        if mmco5 {
            // The picture's POC becomes relative to itself (8.2.1), and the
            // pictures before it are output first.
            match structure {
                Structure::Frame => {
                    let temp = field_poc[0].min(field_poc[1]);
                    field_poc = [field_poc[0] - temp, field_poc[1] - temp];
                }
                field => field_poc[field.parity()] = 0,
            }
            while self.bump() {}
            self.epoch += 1;
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = if structure == Structure::Bottom {
                0
            } else {
                field_poc[0]
            };
            self.prev_frame_num_offset = 0;
            self.prev_frame_num = 0;
        }
        if hdr.nal_ref_idc != 0 {
            self.prev_ref_frame_num = if mmco5 { 0 } else { hdr.frame_num };
        }
        let reference = if hdr.nal_ref_idc != 0 { bits } else { 0 };
        match existing {
            Some(index) => {
                let pic = &mut self.dpb[index];
                pic.frame = Arc::new(current.frame);
                pic.motion = Arc::new(current.motion);
                pic.field_poc[structure.parity()] = field_poc[structure.parity()];
                pic.fields |= bits;
                pic.reference |= reference;
                pic.long_idx = if pic.reference != 0 { long_idx } else { None };
                pic.open = false;
                if mmco5 {
                    pic.frame_num = 0;
                    pic.epoch = self.epoch;
                }
            }
            None => {
                let pic = StoredPic {
                    id: current.id,
                    frame: Arc::new(current.frame),
                    motion: Arc::new(current.motion),
                    field_poc,
                    fields: bits,
                    field_picture: structure.is_field(),
                    frame_num: if mmco5 { 0 } else { hdr.frame_num },
                    reference,
                    long_idx: if reference != 0 { long_idx } else { None },
                    needed_for_output: true,
                    open: structure.is_field(),
                    epoch: self.epoch,
                    sps_id: sps.id,
                };
                if reference == 0 && !pic.open && self.output_directly(&sps, &pic) {
                    // A non-reference picture earlier in output order than
                    // every stored one leaves without being stored, rather
                    // than evicting a reference picture (C.4.5.2).
                    let picture = crop(&pic.frame, pic.poc(), Some(&sps));
                    self.output.push(picture);
                } else {
                    self.make_room(&sps);
                    self.dpb.push(pic);
                }
            }
        }
        if let Some(reorder) = sps.max_num_reorder_frames {
            while self
                .dpb
                .iter()
                .filter(|p| p.needed_for_output && !p.open)
                .count()
                > reorder as usize
            {
                if !self.bump() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Removes pictures that are neither referenced nor waiting for output,
    /// then outputs pictures until the DPB has room for one more.
    /// Whether the non-reference picture `pic` goes straight to output: the
    /// buffer has no room for it without bumping, and it precedes every
    /// picture waiting for output (C.4.5.2). Bumps the pictures that precede
    /// it until there is room or it is next.
    fn output_directly(&mut self, sps: &Sps, pic: &StoredPic) -> bool {
        self.dpb.retain(|p| p.is_ref() || p.needed_for_output);
        let size = sps.max_dpb_frames() as usize;
        while self.dpb.len() >= size {
            let next = self
                .dpb
                .iter()
                .filter(|p| p.needed_for_output && !p.open)
                .map(|p| (p.epoch, p.poc()))
                .min();
            if next.is_none_or(|next| (pic.epoch, pic.poc()) < next) {
                return true;
            }
            self.bump();
        }
        false
    }

    fn make_room(&mut self, sps: &Sps) {
        self.dpb.retain(|p| p.is_ref() || p.needed_for_output);
        let size = sps.max_dpb_frames() as usize;
        while self.dpb.len() >= size {
            if !self.bump() {
                // Every stored picture is a reference: a stream that keeps
                // more than the DPB holds loses its oldest.
                if let Some(oldest) = self.dpb.iter().filter(|p| !p.open).map(|p| p.id).min() {
                    self.dpb.retain(|p| p.id != oldest);
                } else {
                    break;
                }
            }
        }
    }

    /// Outputs the picture first in output order; false when none waits.
    fn bump(&mut self) -> bool {
        let Some(index) = self
            .dpb
            .iter()
            .enumerate()
            .filter(|(_, p)| p.needed_for_output && !p.open)
            .min_by_key(|(_, p)| (p.epoch, p.poc()))
            .map(|(i, _)| i)
        else {
            return false;
        };
        let pic = &mut self.dpb[index];
        pic.needed_for_output = false;
        let sps = self.sps.get(&pic.sps_id);
        let picture = crop(&pic.frame, pic.poc(), sps);
        self.output.push(picture);
        if !self.dpb[index].is_ref() {
            self.dpb.remove(index);
        }
        true
    }

    /// Applies a picture's memory management control operations (8.2.5.4),
    /// returning the long-term frame index it assigns the current picture.
    fn apply_mmcos(
        &mut self,
        ops: &[Mmco],
        hdr: &SliceHeader,
        sps: &Sps,
        structure: Structure,
        current_id: i32,
    ) -> Res<Option<u32>> {
        let field = structure.is_field();
        let max_pic_num = sps.max_frame_num() << u32::from(field);
        let curr_pic_num = if field {
            2 * hdr.frame_num + 1
        } else {
            hdr.frame_num
        };
        // The frame_num (or long-term index) and fields a picture number
        // names.
        let named = |num: u32| -> (u32, u8) {
            if !field {
                (num, 3)
            } else if num & 1 == 1 {
                (num >> 1, structure as u8)
            } else {
                (num >> 1, structure as u8 ^ 3)
            }
        };
        let short_num = |diff: u32| {
            (i64::from(curr_pic_num) - i64::from(diff) - 1).rem_euclid(i64::from(max_pic_num))
                as u32
        };
        let mut assigned = None;
        for op in ops {
            match *op {
                Mmco::ForgetShort(diff) => {
                    let (frame_num, mask) = named(short_num(diff));
                    if let Some(p) = self
                        .dpb
                        .iter_mut()
                        .find(|p| p.frame_num == frame_num && p.is_short(3))
                    {
                        p.reference &= !mask;
                    }
                }
                Mmco::ForgetLong(num) => {
                    let (idx, mask) = named(num);
                    if let Some(p) = self.dpb.iter_mut().find(|p| p.long_idx == Some(idx)) {
                        p.reference &= !mask;
                        if p.reference == 0 {
                            p.long_idx = None;
                        }
                    }
                }
                Mmco::ShortToLong(diff, idx) => {
                    let (frame_num, _) = named(short_num(diff));
                    let target = self
                        .dpb
                        .iter()
                        .position(|p| p.frame_num == frame_num && p.is_short(3));
                    if let Some(target) = target {
                        let target_id = self.dpb[target].id;
                        for p in &mut self.dpb {
                            if p.long_idx == Some(idx) && p.id != target_id {
                                p.reference = 0;
                                p.long_idx = None;
                            }
                        }
                        self.dpb[target].long_idx = Some(idx);
                    }
                }
                Mmco::MaxLongTermIdx(plus1) => {
                    self.max_long_term_idx = plus1.checked_sub(1);
                    for p in &mut self.dpb {
                        if let Some(idx) = p.long_idx {
                            if self.max_long_term_idx.is_none_or(|max| idx > max) {
                                p.reference = 0;
                                p.long_idx = None;
                            }
                        }
                    }
                }
                Mmco::ForgetAll => {
                    for p in &mut self.dpb {
                        p.reference = 0;
                        p.long_idx = None;
                    }
                    self.max_long_term_idx = None;
                }
                Mmco::CurrentToLong(idx) => {
                    for p in &mut self.dpb {
                        if p.long_idx == Some(idx) && p.id != current_id {
                            p.reference = 0;
                            p.long_idx = None;
                        }
                    }
                    assigned = Some(idx);
                }
            }
        }
        Ok(assigned)
    }
}

/// The fields of the frames in `frames`, alternating parities starting with
/// `structure`'s (8.2.4.2.5): each takes the next frame that has a reference
/// field of that parity, and when one parity runs out the other's remaining
/// fields follow.
fn alternate_fields(frames: &[&StoredPic], structure: Structure) -> Vec<RefPic> {
    let same = structure as u8;
    let other = same ^ 3;
    let mut result = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < frames.len() || j < frames.len() {
        while i < frames.len() && frames[i].reference & same == 0 {
            i += 1;
        }
        if i < frames.len() {
            result.push(frames[i].entry(structure));
            i += 1;
        }
        while j < frames.len() && frames[j].reference & other == 0 {
            j += 1;
        }
        if j < frames.len() {
            result.push(frames[j].entry(Structure::field(1 - structure.parity())));
            j += 1;
        }
    }
    result
}

/// Implicit bi-prediction weights `(w0, w1)` per `[refIdxL0][refIdxL1]`.
type ImplicitWeights = Vec<Vec<(i32, i32)>>;

/// Implicit weights and temporal direct scale factors (8.4.1.2.3 and
/// 8.4.2.3.1) of reference lists seen from `cur_poc`.
fn list_tools(
    pps: &Pps,
    lists: [&[RefPic]; 2],
    cur_poc: i32,
) -> (ImplicitWeights, Vec<Option<i32>>) {
    let scale = |pic0: &RefPic, pic1: &RefPic| -> Option<i32> {
        let diff = pic1.poc - pic0.poc;
        if diff == 0 {
            return None;
        }
        let tb = (cur_poc - pic0.poc).clamp(-128, 127);
        let td = diff.clamp(-128, 127);
        let tx = (16384 + (td / 2).abs()) / td;
        Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
    };
    let mut dist_scale = Vec::new();
    let mut implicit = Vec::new();
    if let Some(pic1) = lists[1].first() {
        dist_scale = lists[0]
            .iter()
            .map(|pic0| {
                if pic0.long_term {
                    None
                } else {
                    scale(pic0, pic1)
                }
            })
            .collect();
    }
    if pps.weighted_bipred_idc == 2 {
        implicit = lists[0]
            .iter()
            .map(|pic0| {
                lists[1]
                    .iter()
                    .map(|pic1| {
                        if pic0.long_term || pic1.long_term {
                            return (32, 32);
                        }
                        match scale(pic0, pic1) {
                            Some(dsf) if (-64..=128).contains(&(dsf >> 2)) => {
                                (64 - (dsf >> 2), dsf >> 2)
                            }
                            _ => (32, 32),
                        }
                    })
                    .collect()
            })
            .collect();
    }
    (implicit, dist_scale)
}

/// The per-slice weights and direct scale factors, for the frame (or field)
/// lists and, in an MBAFF frame, for each parity's field lists.
fn slice_tools(
    hdr: &SliceHeader,
    pps: &Pps,
    lists: &[Vec<RefPic>; 2],
    field_refs: &[[Vec<RefPic>; 2]; 2],
    cur_poc: i32,
    field_poc: [i32; 2],
) -> SliceTools {
    let mut tools = SliceTools {
        implicit: Vec::new(),
        dist_scale: Vec::new(),
        implicit_field: [Vec::new(), Vec::new()],
        dist_scale_field: [Vec::new(), Vec::new()],
        poc: cur_poc,
    };
    if hdr.slice_type != SliceType::B {
        return tools;
    }
    (tools.implicit, tools.dist_scale) = list_tools(pps, [&lists[0], &lists[1]], cur_poc);
    if hdr.mbaff {
        for parity in 0..2 {
            let refs = &field_refs[parity];
            (tools.implicit_field[parity], tools.dist_scale_field[parity]) =
                list_tools(pps, [&refs[0], &refs[1]], field_poc[parity]);
        }
    }
    tools
}

fn crop(frame: &Frame, poc: i32, sps: Option<&Sps>) -> DecodedPicture {
    let (left, top, width, height, color) = match sps {
        Some(sps) => (
            sps.crop[0] as usize,
            sps.crop[2] as usize,
            (sps.display_width() as usize).min(frame.width),
            (sps.display_height() as usize).min(frame.height),
            sps.color,
        ),
        None => (0, 0, frame.width, frame.height, Default::default()),
    };
    let plane = |index: usize, x: usize, y: usize, w: usize, h: usize| {
        let stride = frame.stride(index);
        let rows = (0..h).map(|row| (y + row) * stride + x);
        match &frame.planes {
            Planes::Narrow(planes) => {
                let mut out = Vec::with_capacity(w * h);
                for start in rows {
                    out.extend_from_slice(&planes[index][start..start + w]);
                }
                out
            }
            Planes::Wide(planes) => {
                let mut out = Vec::with_capacity(w * h * 2);
                for start in rows {
                    let samples = &planes[index][start..start + w];
                    out.extend(samples.iter().flat_map(|sample| sample.to_le_bytes()));
                }
                out
            }
        }
    };
    let shift = frame.chroma_shift_y;
    let (cw, ch) = (width.div_ceil(2), (height + shift) >> shift);
    DecodedPicture {
        width: width as u32,
        height: height as u32,
        bit_depth: frame.depth[0],
        planes: [
            plane(0, left, top, width, height),
            plane(1, left / 2, top >> shift, cw, ch),
            plane(2, left / 2, top >> shift, cw, ch),
        ],
        chroma_format_idc: if shift == 0 { 2 } else { 1 },
        poc,
        full_range: color.full_range,
        matrix_coefficients: color.matrix_coefficients,
    }
}

/// Splits an `avcC` record (ISO/IEC 14496-15 5.3.3.1) into its NAL length
/// size and parameter set NAL units.
pub fn parse_avcc(record: &[u8]) -> Result<(usize, Vec<Vec<u8>>), H264Error> {
    let bad = || malformed("avcC record is truncated");
    if record.len() < 7 || record[0] != 1 {
        return Err(malformed("avcC record has an unknown version"));
    }
    let length_size = usize::from(record[4] & 3) + 1;
    let mut units = Vec::new();
    let mut pos = 5;
    let read_list = |pos: &mut usize, count: usize, units: &mut Vec<Vec<u8>>| -> Res<()> {
        for _ in 0..count {
            let len = usize::from(u16::from_be_bytes([
                *record.get(*pos).ok_or_else(bad)?,
                *record.get(*pos + 1).ok_or_else(bad)?,
            ]));
            *pos += 2;
            units.push(record.get(*pos..*pos + len).ok_or_else(bad)?.to_vec());
            *pos += len;
        }
        Ok(())
    };
    let sps_count = usize::from(record[pos] & 0x1F);
    pos += 1;
    read_list(&mut pos, sps_count, &mut units)?;
    let pps_count = usize::from(*record.get(pos).ok_or_else(bad)?);
    pos += 1;
    read_list(&mut pos, pps_count, &mut units)?;
    Ok((length_size, units))
}
