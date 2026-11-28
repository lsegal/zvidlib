//! The reference motion vector stack (§7.10.2 `find_mv_stack`) for the blocks this encoder codes
//! in an inter frame: single prediction from `LAST_FRAME`, identity global motion, no reference
//! frame motion vectors (`use_ref_frame_mvs = 0`) and `allow_high_precision_mv = 0`. Every block of
//! an inter frame is such a block, so every candidate a neighbor offers is a `LAST_FRAME`
//! candidate, and the process reduces to the spatial scans, the weighting and sorting, the extra
//! search and the context derivation, which follow the specification step by step.

use super::BlockInfo;

/// `REF_CAT_LEVEL`.
const REF_CAT_LEVEL: u32 = 640;
/// `MAX_REF_MV_STACK_SIZE`.
const MAX_REF_MV_STACK_SIZE: usize = 8;
/// `MV_BORDER`, in 1/8 samples.
const MV_BORDER: i32 = 128;

/// What `find_mv_stack` leaves behind for the mode and motion vector syntax of one block.
#[derive(Clone, Debug)]
pub(super) struct MvStack {
    /// `NumMvFound`.
    pub(super) num_found: usize,
    /// `RefStackMv[idx][0]` after clamping, `[row, col]` in 1/8 samples. Entries `0` and `1` are
    /// always valid: the extra search fills them with the (zero) global motion vector.
    pub(super) mvs: [[i32; 2]; MAX_REF_MV_STACK_SIZE],
    /// `DrlCtxStack`.
    pub(super) drl_ctx: [usize; MAX_REF_MV_STACK_SIZE],
    /// `NewMvContext`.
    pub(super) new_mv_ctx: usize,
    /// `RefMvContext`.
    pub(super) ref_mv_ctx: usize,
    /// `ZeroMvContext`, always 0 without temporal candidates.
    pub(super) zero_mv_ctx: usize,
}

/// The frame's mode info grid, as `find_mv_stack` reads it.
pub(super) struct Grid<'g> {
    pub(super) info: &'g [BlockInfo],
    pub(super) mi_cols: usize,
    pub(super) mi_rows: usize,
}

impl Grid<'_> {
    fn at(&self, row: usize, col: usize) -> &BlockInfo {
        &self.info[row * self.mi_cols + col]
    }

    /// `is_inside` for the frame's single tile.
    fn is_inside(&self, row: isize, col: isize) -> bool {
        row >= 0 && col >= 0 && (row as usize) < self.mi_rows && (col as usize) < self.mi_cols
    }
}

/// `lower_mv_precision` with `allow_high_precision_mv = 0` and `force_integer_mv = 0`.
fn lower_precision(mv: [i32; 2]) -> [i32; 2] {
    mv.map(|component| {
        if component & 1 == 0 {
            component
        } else if component > 0 {
            component - 1
        } else {
            component + 1
        }
    })
}

struct Search<'g> {
    grid: &'g Grid<'g>,
    mi_row: usize,
    mi_col: usize,
    bw4: usize,
    num_found: usize,
    new_mv_count: usize,
    found_match: bool,
    mvs: [[i32; 2]; MAX_REF_MV_STACK_SIZE],
    weights: [u32; MAX_REF_MV_STACK_SIZE],
}

impl Search<'_> {
    fn scan_row(&mut self, delta_row: isize) {
        let bw4 = self.bw4;
        let end4 = bw4.min(self.grid.mi_cols - self.mi_col).min(16);
        let mut delta_col = 0isize;
        let use_step16 = bw4 >= 16;
        let mut delta_row = delta_row;
        if delta_row.abs() > 1 {
            delta_row += (self.mi_row & 1) as isize;
            delta_col = 1 - (self.mi_col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let row = self.mi_row as isize + delta_row;
            let col = self.mi_col as isize + delta_col + i as isize;
            if !self.grid.is_inside(row, col) {
                break;
            }
            let candidate = self.grid.at(row as usize, col as usize);
            let mut len = bw4.min(1 << candidate.bsl);
            if delta_row.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_candidate(row as usize, col as usize, len as u32 * 2);
            i += len;
        }
    }

    fn scan_col(&mut self, delta_col: isize) {
        let bh4 = self.bw4;
        let end4 = bh4.min(self.grid.mi_rows - self.mi_row).min(16);
        let mut delta_row = 0isize;
        let use_step16 = bh4 >= 16;
        let mut delta_col = delta_col;
        if delta_col.abs() > 1 {
            delta_row = 1 - (self.mi_row & 1) as isize;
            delta_col += (self.mi_col & 1) as isize;
        }
        let mut i = 0;
        while i < end4 {
            let row = self.mi_row as isize + delta_row + i as isize;
            let col = self.mi_col as isize + delta_col;
            if !self.grid.is_inside(row, col) {
                break;
            }
            let candidate = self.grid.at(row as usize, col as usize);
            let mut len = bh4.min(1 << candidate.bsl);
            if delta_col.abs() > 1 {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_candidate(row as usize, col as usize, len as u32 * 2);
            i += len;
        }
    }

    fn scan_point(&mut self, delta_row: isize, delta_col: isize) {
        let row = self.mi_row as isize + delta_row;
        let col = self.mi_col as isize + delta_col;
        if self.grid.is_inside(row, col) && self.grid.at(row as usize, col as usize).written {
            self.add_candidate(row as usize, col as usize, 4);
        }
    }

    /// `add_ref_mv_candidate` and `search_stack` for a `LAST_FRAME` neighbor, which is every
    /// neighbor an inter frame of this encoder has.
    fn add_candidate(&mut self, row: usize, col: usize, weight: u32) {
        let candidate = *self.grid.at(row, col);
        let mv = lower_precision(candidate.mv);
        if candidate.newmv {
            self.new_mv_count += 1;
        }
        self.found_match = true;
        match self.mvs[..self.num_found].iter().position(|&m| m == mv) {
            Some(index) => self.weights[index] += weight,
            None if self.num_found < MAX_REF_MV_STACK_SIZE => {
                self.mvs[self.num_found] = mv;
                self.weights[self.num_found] = weight;
                self.num_found += 1;
            }
            None => {}
        }
    }

    fn sort(&mut self, start: usize, end: usize) {
        let mut end = end;
        while end > start {
            let mut new_end = start;
            for index in start + 1..end {
                if self.weights[index - 1] < self.weights[index] {
                    self.weights.swap(index - 1, index);
                    self.mvs.swap(index - 1, index);
                    new_end = index;
                }
            }
            end = new_end;
        }
    }

    /// `extra_search` for a single reference.
    fn extra_search(&mut self) {
        let w4 = self.bw4.min(16).min(self.grid.mi_cols - self.mi_col);
        let h4 = self.bw4.min(16).min(self.grid.mi_rows - self.mi_row);
        let count = w4.min(h4);
        for pass in 0..2 {
            let mut index = 0;
            while index < count && self.num_found < 2 {
                let (row, col) = if pass == 0 {
                    (self.mi_row as isize - 1, (self.mi_col + index) as isize)
                } else {
                    ((self.mi_row + index) as isize, self.mi_col as isize - 1)
                };
                if !self.grid.is_inside(row, col) {
                    break;
                }
                let candidate = *self.grid.at(row as usize, col as usize);
                // `add_extra_mv_candidate`: every neighbor is a `LAST_FRAME` block whose sign
                // bias matches, so its motion vector is taken unchanged.
                if !self.mvs[..self.num_found].contains(&candidate.mv) {
                    self.mvs[self.num_found] = candidate.mv;
                    self.weights[self.num_found] = 2;
                    self.num_found += 1;
                }
                index += 1 << candidate.bsl;
            }
        }
        for index in self.num_found..2 {
            self.mvs[index] = [0, 0];
        }
    }
}

/// `find_mv_stack( 0 )` for the square `bw4 x bw4` (in 4x4 units) block at `(mi_row, mi_col)`.
pub(super) fn find_mv_stack(grid: &Grid<'_>, mi_row: usize, mi_col: usize, bw4: usize) -> MvStack {
    let mut search = Search {
        grid,
        mi_row,
        mi_col,
        bw4,
        num_found: 0,
        new_mv_count: 0,
        found_match: false,
        mvs: [[0; 2]; MAX_REF_MV_STACK_SIZE],
        weights: [0; MAX_REF_MV_STACK_SIZE],
    };
    search.scan_row(-1);
    let mut found_above = search.found_match;
    search.found_match = false;
    search.scan_col(-1);
    let mut found_left = search.found_match;
    search.found_match = false;
    if bw4 <= 16 {
        search.scan_point(-1, bw4 as isize);
    }
    if search.found_match {
        found_above = true;
    }
    let close_matches = usize::from(found_above) + usize::from(found_left);
    let num_nearest = search.num_found;
    let num_new = search.new_mv_count;
    for weight in &mut search.weights[..num_nearest] {
        *weight += REF_CAT_LEVEL;
    }
    search.found_match = false;
    search.scan_point(-1, -1);
    if search.found_match {
        found_above = true;
    }
    search.found_match = false;
    search.scan_row(-3);
    if search.found_match {
        found_above = true;
    }
    search.found_match = false;
    search.scan_col(-3);
    if search.found_match {
        found_left = true;
    }
    search.found_match = false;
    if bw4 > 1 {
        search.scan_row(-5);
    }
    if search.found_match {
        found_above = true;
    }
    search.found_match = false;
    if bw4 > 1 {
        search.scan_col(-5);
    }
    if search.found_match {
        found_left = true;
    }
    let total_matches = usize::from(found_above) + usize::from(found_left);
    search.sort(0, num_nearest);
    search.sort(num_nearest, search.num_found);
    if search.num_found < 2 {
        search.extra_search();
    }

    // `context_and_clamping`.
    let mut drl_ctx = [0; MAX_REF_MV_STACK_SIZE];
    for index in 0..search.num_found {
        let mut z = 0;
        if index + 1 < search.num_found {
            let (w0, w1) = (search.weights[index], search.weights[index + 1]);
            if w0 >= REF_CAT_LEVEL {
                if w1 < REF_CAT_LEVEL {
                    z = 1;
                }
            } else {
                z = 2;
            }
        }
        drl_ctx[index] = z;
    }
    let size = (bw4 * 4) as i32;
    let bw4 = bw4 as i32;
    let to_top = -(mi_row as i32 * 4 * 8);
    let to_bottom = (grid.mi_rows as i32 - bw4 - mi_row as i32) * 4 * 8;
    let to_left = -(mi_col as i32 * 4 * 8);
    let to_right = (grid.mi_cols as i32 - bw4 - mi_col as i32) * 4 * 8;
    let border = MV_BORDER + size * 8;
    for mv in &mut search.mvs[..search.num_found] {
        mv[0] = mv[0].clamp(to_top - border, to_bottom + border);
        mv[1] = mv[1].clamp(to_left - border, to_right + border);
    }
    let (new_mv_ctx, ref_mv_ctx) = match close_matches {
        0 => (total_matches.min(1), total_matches),
        1 => (3 - num_new.min(1), 2 + total_matches),
        _ => (5 - num_new.min(1), 5),
    };
    MvStack {
        num_found: search.num_found,
        mvs: search.mvs,
        drl_ctx,
        new_mv_ctx,
        ref_mv_ctx,
        zero_mv_ctx: 0,
    }
}
