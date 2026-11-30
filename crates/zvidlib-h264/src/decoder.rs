//! The decoding process around the slices: NAL unit handling, picture order
//! counts (clause 8.2.1), reference picture lists (clause 8.2.4), reference
//! marking (clause 8.2.5) and the output order of decoded pictures.

use std::collections::HashMap;
use std::sync::Arc;

use crate::bitreader::unescape_rbsp;
use crate::deblock::deblock;
use crate::error::{H264Error, Res, malformed, unsupported};
use crate::params::{Pps, Sps};
use crate::picture::{Frame, MbInfo, MbMotion, RefPic, SliceParams};
use crate::slice::{Mmco, SliceHeader, SliceType};
use crate::slice_data::{Coeffs, SliceDecoder, SliceTools};
use crate::transform::{LevelScale4, LevelScale8, level_scale4, level_scale8};

/// A decoded picture, cropped to its display size, in output order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecodedPicture {
    pub width: u32,
    pub height: u32,
    /// Y, Cb and Cr planes, tightly packed; chroma is `width.div_ceil(2)` x
    /// `height.div_ceil(2)`.
    pub planes: [Vec<u8>; 3],
    /// `PicOrderCnt` of the picture within its coded video sequence.
    pub poc: i32,
    /// Whether the VUI signals full-range samples.
    pub full_range: bool,
    /// The VUI `matrix_coefficients`, when signaled.
    pub matrix_coefficients: Option<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Marking {
    Unused,
    Short,
    Long(u32),
}

#[derive(Debug)]
struct StoredPic {
    id: i32,
    frame: Arc<Frame>,
    motion: Arc<Vec<MbMotion>>,
    poc: i32,
    frame_num: u32,
    marking: Marking,
    needed_for_output: bool,
    /// Increases at every IDR picture and memory_management_control_operation
    /// 5, so output order sorts across POC resets.
    epoch: u64,
    sps_id: u32,
}

impl StoredPic {
    fn is_short(&self) -> bool {
        self.marking == Marking::Short
    }

    fn long_idx(&self) -> Option<u32> {
        match self.marking {
            Marking::Long(idx) => Some(idx),
            _ => None,
        }
    }
}

/// The picture being decoded.
struct Current {
    hdr: SliceHeader,
    sps: Sps,
    frame: Frame,
    mbs: Vec<MbInfo>,
    motion: Vec<MbMotion>,
    slices: Vec<SliceParams>,
    poc: i32,
    id: i32,
    scale4: Box<[LevelScale4; 6]>,
    scale8: Box<[LevelScale8; 2]>,
    scaling_pps: Vec<u8>,
}

/// A frame-coded H.264 decoder for 8-bit 4:2:0 Constrained Baseline, Main
/// and High streams.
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
        while self.bump() {}
        self.dpb.retain(|p| p.marking != Marking::Unused);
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
            let header_changed = hdr.frame_num != prev.frame_num
                || hdr.pps_id != prev.pps_id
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
        if hdr.is_idr() {
            // An IDR picture outputs everything before it first.
            while self.bump() {}
            for pic in &mut self.dpb {
                pic.marking = Marking::Unused;
            }
            self.dpb.retain(|p| p.needed_for_output);
            self.epoch += 1;
            self.prev_ref_frame_num = 0;
            self.max_long_term_idx = None;
        } else if self.started {
            self.fill_frame_num_gap(hdr, sps)?;
        }
        let poc = self.picture_order_count(hdr, sps);
        let width = sps.coded_width() as usize;
        let height = sps.coded_height() as usize;
        let mb_count = (sps.width_mbs * sps.height_mbs) as usize;
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let scale4 = Box::new(std::array::from_fn(|i| level_scale4(&pps.scaling.list4[i])));
        let scale8 = Box::new(std::array::from_fn(|i| level_scale8(&pps.scaling.list8[i])));
        self.current = Some(Current {
            hdr: hdr.clone(),
            sps: sps.clone(),
            frame: Frame::new(width, height),
            mbs: vec![MbInfo::default(); mb_count],
            motion: vec![MbMotion::default(); mb_count],
            slices: Vec::new(),
            poc,
            id,
            scale4,
            scale8,
            scaling_pps: pps_rbsp.to_vec(),
        });
        self.started = true;
        Ok(())
    }

    /// PicOrderCnt of the current frame (8.2.1); also updates the state the
    /// next picture's derivation needs.
    fn picture_order_count(&mut self, hdr: &SliceHeader, sps: &Sps) -> i32 {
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
                bottom = top + hdr.delta_poc_bottom;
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
                    top = expected + hdr.delta_poc[0];
                    bottom = top + sps.offset_for_top_to_bottom_field + hdr.delta_poc[1];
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
        top.min(bottom)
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
            .filter(|p| p.marking != Marking::Unused)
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
            self.next_id = self.next_id.wrapping_add(1);
            self.dpb.push(StoredPic {
                id,
                frame: source.0.clone(),
                motion: Arc::new(vec![MbMotion::default(); source.1.len()]),
                poc: 0,
                frame_num,
                marking: Marking::Short,
                needed_for_output: false,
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
        let refs = self
            .dpb
            .iter()
            .filter(|p| p.marking != Marking::Unused)
            .count();
        if refs as u32 >= sps.max_num_ref_frames.max(1) {
            if let Some(oldest) = self
                .dpb
                .iter_mut()
                .filter(|p| p.is_short())
                .min_by_key(|p| Self::frame_num_wrap(p.frame_num, frame_num, max))
            {
                oldest.marking = Marking::Unused;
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
        let current = self.current.as_mut().expect("a picture is being decoded");
        let tools = slice_tools(&hdr, pps, &lists, current.poc);
        current.slices.push(SliceParams {
            disable_deblocking_filter_idc: hdr.disable_deblocking_filter_idc,
            alpha_offset: hdr.alpha_offset,
            beta_offset: hdr.beta_offset,
            chroma_qp_offset: [
                pps.chroma_qp_index_offset,
                pps.second_chroma_qp_index_offset,
            ],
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
            scale4: &current.scale4,
            scale8: &current.scale8,
            tools,
            mb_addr: 0,
            mb_x: 0,
            mb_y: 0,
            qp: 0,
            prev_qp_delta_nonzero: false,
            coeffs: Coeffs::new(),
            pcm: [0; 384],
        };
        decoder.decode(rbsp)
    }

    /// The reference picture lists of a slice (8.2.4), modified and sized to
    /// its active reference counts.
    fn ref_lists(&self, hdr: &SliceHeader, sps: &Sps) -> Res<[Vec<RefPic>; 2]> {
        if hdr.slice_type == SliceType::I {
            return Ok([Vec::new(), Vec::new()]);
        }
        let current = self.current.as_ref().expect("a picture is being decoded");
        let max = sps.max_frame_num();
        let cur_poc = current.poc;
        let to_ref = |p: &StoredPic| RefPic {
            id: p.id,
            poc: p.poc,
            long_term: p.long_idx().is_some(),
            frame: p.frame.clone(),
            motion: p.motion.clone(),
        };
        let mut short: Vec<&StoredPic> = self.dpb.iter().filter(|p| p.is_short()).collect();
        let mut long: Vec<&StoredPic> =
            self.dpb.iter().filter(|p| p.long_idx().is_some()).collect();
        long.sort_by_key(|p| p.long_idx());
        let mut lists: [Vec<&StoredPic>; 2] = [Vec::new(), Vec::new()];
        if hdr.slice_type == SliceType::P {
            short.sort_by_key(|p| {
                std::cmp::Reverse(Self::frame_num_wrap(p.frame_num, hdr.frame_num, max))
            });
            lists[0] = short.into_iter().chain(long.iter().copied()).collect();
        } else {
            let mut before: Vec<&StoredPic> =
                short.iter().copied().filter(|p| p.poc < cur_poc).collect();
            let mut after: Vec<&StoredPic> =
                short.iter().copied().filter(|p| p.poc > cur_poc).collect();
            before.sort_by_key(|p| std::cmp::Reverse(p.poc));
            after.sort_by_key(|p| p.poc);
            lists[0] = before
                .iter()
                .chain(after.iter())
                .chain(long.iter())
                .copied()
                .collect();
            lists[1] = after
                .iter()
                .chain(before.iter())
                .chain(long.iter())
                .copied()
                .collect();
            if lists[1].len() > 1
                && lists[0]
                    .iter()
                    .map(|p| p.id)
                    .eq(lists[1].iter().map(|p| p.id))
            {
                lists[1].swap(0, 1);
            }
        }
        let mut result: [Vec<RefPic>; 2] = [Vec::new(), Vec::new()];
        for list in 0..2 {
            let active = hdr.num_ref_idx_active[list] as usize;
            if active == 0 {
                continue;
            }
            let mut entries: Vec<Option<&StoredPic>> =
                lists[list].iter().copied().map(Some).collect();
            entries.resize(active.max(entries.len()), None);
            entries.truncate(active);
            // Modification (8.2.4.3).
            let mut pred = hdr.frame_num as i32;
            for (index, &(idc, value)) in hdr.ref_list_modification[list].iter().enumerate() {
                if index >= active {
                    break;
                }
                let target: Option<&StoredPic> = if idc < 2 {
                    let diff = value as i32 + 1;
                    let mut no_wrap = if idc == 0 { pred - diff } else { pred + diff };
                    if no_wrap < 0 {
                        no_wrap += max as i32;
                    } else if no_wrap >= max as i32 {
                        no_wrap -= max as i32;
                    }
                    pred = no_wrap;
                    let pic_num = if no_wrap > hdr.frame_num as i32 {
                        no_wrap - max as i32
                    } else {
                        no_wrap
                    };
                    self.dpb.iter().find(|p| {
                        p.is_short()
                            && Self::frame_num_wrap(p.frame_num, hdr.frame_num, max) == pic_num
                    })
                } else {
                    self.dpb.iter().find(|p| p.long_idx() == Some(value))
                };
                let Some(target) = target else {
                    return Err(malformed(
                        "reference list modification names a missing picture",
                    ));
                };
                entries.insert(index, Some(target));
                let mut k = index + 1;
                while k < entries.len() {
                    if entries[k].is_some_and(|p| p.id == target.id) {
                        entries.remove(k);
                    } else {
                        k += 1;
                    }
                }
                entries.truncate(active);
            }
            // Entries no picture fills are concealed with the first one.
            let fallback = entries.iter().flatten().next().copied();
            for entry in entries {
                if let Some(pic) = entry.or(fallback) {
                    result[list].push(to_ref(pic));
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
        deblock(
            &mut current.frame,
            &current.mbs,
            &current.motion,
            &current.slices,
            sps.width_mbs as usize,
            sps.height_mbs as usize,
        );
        let hdr = current.hdr.clone();
        let mut marking = Marking::Unused;
        let mmco5 = hdr.has_mmco5();
        if hdr.nal_ref_idc != 0 {
            marking = Marking::Short;
            if hdr.is_idr() {
                if hdr.long_term_reference {
                    marking = Marking::Long(0);
                    self.max_long_term_idx = Some(0);
                }
            } else if let Some(ops) = &hdr.mmcos {
                marking = self.apply_mmcos(ops, &hdr, &sps)?;
            } else {
                self.sliding_window(&sps, hdr.frame_num);
            }
        }
        let mut poc = current.poc;
        if mmco5 {
            // The picture's POC becomes relative to itself (8.2.1), and the
            // pictures before it are output first.
            poc = 0;
            while self.bump() {}
            self.epoch += 1;
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num_offset = 0;
            self.prev_frame_num = 0;
        }
        if hdr.nal_ref_idc != 0 {
            self.prev_ref_frame_num = if mmco5 { 0 } else { hdr.frame_num };
        }
        let pic = StoredPic {
            id: current.id,
            frame: Arc::new(current.frame),
            motion: Arc::new(current.motion),
            poc,
            frame_num: if mmco5 { 0 } else { hdr.frame_num },
            marking,
            needed_for_output: true,
            epoch: self.epoch,
            sps_id: sps.id,
        };
        self.make_room(&sps);
        self.dpb.push(pic);
        let reorder = sps.max_num_reorder_frames;
        if let Some(reorder) = reorder {
            while self.dpb.iter().filter(|p| p.needed_for_output).count() > reorder as usize {
                self.bump();
            }
        }
        Ok(())
    }

    /// Removes pictures that are neither referenced nor waiting for output,
    /// then outputs pictures until the DPB has room for one more.
    fn make_room(&mut self, sps: &Sps) {
        self.dpb
            .retain(|p| p.marking != Marking::Unused || p.needed_for_output);
        let size = sps.max_dpb_frames() as usize;
        while self.dpb.len() >= size {
            if !self.bump() {
                // Every stored picture is a reference: a stream that keeps
                // more than the DPB holds loses its oldest.
                if let Some(oldest) = self.dpb.iter().map(|p| p.id).min() {
                    self.dpb.retain(|p| p.id != oldest);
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
            .filter(|(_, p)| p.needed_for_output)
            .min_by_key(|(_, p)| (p.epoch, p.poc))
            .map(|(i, _)| i)
        else {
            return false;
        };
        let pic = &mut self.dpb[index];
        pic.needed_for_output = false;
        let sps = self.sps.get(&pic.sps_id);
        let picture = crop(&pic.frame, pic.poc, sps);
        self.output.push(picture);
        if self.dpb[index].marking == Marking::Unused {
            self.dpb.remove(index);
        }
        true
    }

    fn apply_mmcos(&mut self, ops: &[Mmco], hdr: &SliceHeader, sps: &Sps) -> Res<Marking> {
        let max = sps.max_frame_num();
        let cur_pic_num = hdr.frame_num as i32;
        let mut marking = Marking::Short;
        for op in ops {
            match *op {
                Mmco::ForgetShort(diff) => {
                    let pic_num = cur_pic_num - (diff as i32 + 1);
                    for p in &mut self.dpb {
                        if p.is_short()
                            && Self::frame_num_wrap(p.frame_num, hdr.frame_num, max) == pic_num
                        {
                            p.marking = Marking::Unused;
                        }
                    }
                }
                Mmco::ForgetLong(num) => {
                    for p in &mut self.dpb {
                        if p.long_idx() == Some(num) {
                            p.marking = Marking::Unused;
                        }
                    }
                }
                Mmco::ShortToLong(diff, idx) => {
                    let pic_num = cur_pic_num - (diff as i32 + 1);
                    let target = self.dpb.iter().position(|p| {
                        p.is_short()
                            && Self::frame_num_wrap(p.frame_num, hdr.frame_num, max) == pic_num
                    });
                    if let Some(target) = target {
                        for p in &mut self.dpb {
                            if p.long_idx() == Some(idx) {
                                p.marking = Marking::Unused;
                            }
                        }
                        self.dpb[target].marking = Marking::Long(idx);
                    }
                }
                Mmco::MaxLongTermIdx(plus1) => {
                    self.max_long_term_idx = plus1.checked_sub(1);
                    for p in &mut self.dpb {
                        if let Some(idx) = p.long_idx() {
                            if self.max_long_term_idx.is_none_or(|max| idx > max) {
                                p.marking = Marking::Unused;
                            }
                        }
                    }
                }
                Mmco::ForgetAll => {
                    for p in &mut self.dpb {
                        p.marking = Marking::Unused;
                    }
                    self.max_long_term_idx = None;
                }
                Mmco::CurrentToLong(idx) => {
                    for p in &mut self.dpb {
                        if p.long_idx() == Some(idx) {
                            p.marking = Marking::Unused;
                        }
                    }
                    marking = Marking::Long(idx);
                }
            }
        }
        Ok(marking)
    }
}

/// Implicit weights and temporal direct scale factors (8.4.1.2.3 and
/// 8.4.2.3.1).
fn slice_tools(hdr: &SliceHeader, pps: &Pps, lists: &[Vec<RefPic>; 2], cur_poc: i32) -> SliceTools {
    let mut tools = SliceTools {
        implicit: Vec::new(),
        dist_scale: Vec::new(),
    };
    if hdr.slice_type != SliceType::B {
        return tools;
    }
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
    if let Some(pic1) = lists[1].first() {
        tools.dist_scale = lists[0]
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
        tools.implicit = lists[0]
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
        let mut out = Vec::with_capacity(w * h);
        for row in 0..h {
            let start = (y + row) * stride + x;
            out.extend_from_slice(&frame.planes[index][start..start + w]);
        }
        out
    };
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    DecodedPicture {
        width: width as u32,
        height: height as u32,
        planes: [
            plane(0, left, top, width, height),
            plane(1, left / 2, top / 2, cw, ch),
            plane(2, left / 2, top / 2, cw, ch),
        ],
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
