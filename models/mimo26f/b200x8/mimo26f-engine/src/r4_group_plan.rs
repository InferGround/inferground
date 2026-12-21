//! Expert-major metadata over the existing mod-8 cell identity.
//! No GPU storage, numerical operation, KV publication or backend is installed here.
use crate::ep8_moe::{Cell, MoeShardPlan};
use crate::{Error, Result};
use std::collections::BTreeSet;
use std::ops::Range;

const CARDS: usize = 8;
const EXPERTS: usize = 256;
const LOCAL_EXPERTS: usize = EXPERTS / CARDS;
const TOP_K: usize = 8;
const MAX_TOKENS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Gate,
    Up,
    Down,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub tensor_layer: u32,
    pub expert: u16,
    pub projection: Projection,
    pub input_rows: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    tensor_layer: u32,
    owner: u8,
    global_tokens: u32,
    counts: [usize; LOCAL_EXPERTS],
    offsets: [usize; LOCAL_EXPERTS + 1],
    packed_to_cell: Vec<usize>,
    cell_to_packed: Vec<usize>,
}

impl Plan {
    pub fn from_moe(plan: &MoeShardPlan, owner: u8) -> Result<Self> {
        if owner as usize >= CARDS
            || plan.cards() != CARDS as u32
            || plan.hidden() != 6144
            || plan.k() != TOP_K as u32
        {
            return Err(error("unsupported fixed MIMO26F geometry or owner"));
        }
        Self::build(
            plan.tensor_layer(),
            owner,
            plan.n_tok(),
            plan.cells(owner as u32),
        )
    }

    /// Preserve input cell order inside each expert and explicitly invert it.
    /// The checkpoint layer is an identity; sparse-layer eligibility belongs to
    /// the caller's immutable resident inventory, not to the EP ordinal.
    pub fn build(tensor_layer: u32, owner: u8, global_tokens: u32, cells: &[Cell]) -> Result<Self> {
        if owner as usize >= CARDS || !(1..=MAX_TOKENS).contains(&(global_tokens as usize)) {
            return Err(error("owner or global token capacity is invalid"));
        }
        if cells.len() > global_tokens as usize * TOP_K {
            return Err(error("physical rows exceed the token-slot capacity"));
        }
        let mut counts = [0; LOCAL_EXPERTS];
        let mut seen_slots = BTreeSet::new();
        let mut seen_experts = BTreeSet::new();
        for cell in cells {
            if cell.token >= global_tokens
                || cell.slot as usize >= TOP_K
                || cell.card != owner
                || cell.expert as usize >= EXPERTS
                || cell.expert as usize % CARDS != owner as usize
            {
                return Err(error(
                    "cell identity does not belong to this owner and batch",
                ));
            }
            if !seen_slots.insert((cell.token, cell.slot))
                || !seen_experts.insert((cell.token, cell.expert))
            {
                return Err(error("duplicate token-slot or token-expert identity"));
            }
            counts[cell.expert as usize / CARDS] += 1;
        }
        if counts.iter().any(|&count| count > global_tokens as usize) {
            return Err(error("expert rows exceed the unique-token capacity"));
        }
        let mut offsets = [0; LOCAL_EXPERTS + 1];
        for expert in 0..LOCAL_EXPERTS {
            offsets[expert + 1] = offsets[expert] + counts[expert];
        }
        let mut next = offsets;
        let mut packed_to_cell = vec![usize::MAX; cells.len()];
        let mut cell_to_packed = vec![usize::MAX; cells.len()];
        for (cell_index, cell) in cells.iter().enumerate() {
            let local = cell.expert as usize / CARDS;
            let packed = next[local];
            next[local] += 1;
            packed_to_cell[packed] = cell_index;
            cell_to_packed[cell_index] = packed;
        }
        Ok(Self {
            tensor_layer,
            owner,
            global_tokens,
            counts,
            offsets,
            packed_to_cell,
            cell_to_packed,
        })
    }

    pub fn tensor_layer(&self) -> u32 {
        self.tensor_layer
    }
    pub fn owner(&self) -> u8 {
        self.owner
    }
    pub fn global_tokens(&self) -> u32 {
        self.global_tokens
    }
    pub fn counts(&self) -> &[usize; LOCAL_EXPERTS] {
        &self.counts
    }
    pub fn offsets(&self) -> &[usize; LOCAL_EXPERTS + 1] {
        &self.offsets
    }
    pub fn packed_to_cell(&self) -> &[usize] {
        &self.packed_to_cell
    }
    pub fn cell_to_packed(&self) -> &[usize] {
        &self.cell_to_packed
    }
    pub fn physical_rows(&self) -> usize {
        self.packed_to_cell.len()
    }
    pub fn gate_up_logical_rows(&self) -> usize {
        self.physical_rows() * 2
    }

    fn problem(&self, local: usize, projection: Projection) -> Problem {
        Problem {
            tensor_layer: self.tensor_layer,
            expert: (local * CARDS + self.owner as usize) as u16,
            projection,
            input_rows: self.offsets[local]..self.offsets[local + 1],
        }
    }

    pub fn gate_up_problems(&self) -> impl Iterator<Item = Problem> + '_ {
        (0..LOCAL_EXPERTS).flat_map(move |local| {
            [
                self.problem(local, Projection::Gate),
                self.problem(local, Projection::Up),
            ]
        })
    }
    pub fn down_problems(&self) -> impl Iterator<Item = Problem> + '_ {
        (0..LOCAL_EXPERTS).map(move |local| self.problem(local, Projection::Down))
    }
}

fn error(message: &str) -> Error {
    Error::new(format!("r4-group-plan: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells(tokens: u32, owner: u8, mode: usize) -> Vec<Cell> {
        let mut output = Vec::new();
        for token in 0..tokens {
            for slot in 0..TOP_K as u8 {
                let expert = match mode {
                    0 => ((token as usize * 17 + slot as usize * 19) % EXPERTS) as u16,
                    1 => owner as u16 + CARDS as u16 * ((token + slot as u32) % 32) as u16,
                    2 => owner as u16 + CARDS as u16 * slot as u16,
                    _ => unreachable!(),
                };
                if expert as usize % CARDS == owner as usize {
                    output.push(Cell {
                        token,
                        slot,
                        expert,
                        card: owner,
                    });
                }
            }
        }
        output
    }

    #[test]
    fn all_contract_capacities_preserve_cell_identity_and_gate_up_aliases() {
        for tokens in [1, 8, 32, 64, 512] {
            for owner in 0..CARDS as u8 {
                for mode in 0..3 {
                    for permutation in 0..3 {
                        let mut input = cells(tokens, owner, mode);
                        if permutation == 1 {
                            input.reverse();
                        }
                        if permutation == 2 && !input.is_empty() {
                            let amount = input.len() / 3;
                            input.rotate_left(amount);
                        }
                        let plan = Plan::build(77, owner, tokens, &input).unwrap();
                        assert_eq!(plan.offsets[LOCAL_EXPERTS], input.len());
                        assert!(
                            plan.physical_rows() <= 4096 && plan.gate_up_logical_rows() <= 8192
                        );
                        assert!(plan.counts.iter().all(|&count| count <= tokens as usize));
                        for (packed, &original) in plan.packed_to_cell.iter().enumerate() {
                            assert_eq!(plan.cell_to_packed[original], packed);
                        }
                        for local in 0..LOCAL_EXPERTS {
                            let indices =
                                &plan.packed_to_cell[plan.offsets[local]..plan.offsets[local + 1]];
                            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
                            assert!(indices
                                .iter()
                                .all(|&index| input[index].expert as usize / CARDS == local));
                        }
                        let problems: Vec<_> = plan.gate_up_problems().collect();
                        assert_eq!(problems.len(), 64);
                        for pair in problems.chunks_exact(2) {
                            assert_eq!(pair[0].input_rows, pair[1].input_rows);
                            assert_eq!(pair[0].expert, pair[1].expert);
                            assert_eq!(pair[0].tensor_layer, 77);
                            assert_eq!(pair[0].projection, Projection::Gate);
                            assert_eq!(pair[1].projection, Projection::Up);
                        }
                        assert_eq!(plan.down_problems().count(), 32);
                    }
                }
            }
        }
        for owner in 0..8 {
            let plan = Plan::build(3, owner, 1, &[]).unwrap();
            assert_eq!(plan.physical_rows(), 0);
        }
    }

    #[test]
    fn malformed_cells_are_rejected_without_a_gpu_or_weight_read() {
        let good = Cell {
            token: 0,
            slot: 0,
            expert: 0,
            card: 0,
        };
        assert!(Plan::build(3, 8, 1, &[]).is_err());
        assert!(Plan::build(3, 0, 0, &[]).is_err());
        assert!(Plan::build(3, 0, 513, &[]).is_err());
        assert!(Plan::build(3, 0, 1, &[good; 9]).is_err());
        for mode in 0..5 {
            let mut bad = good;
            match mode {
                0 => bad.token = 2,
                1 => bad.slot = 8,
                2 => bad.expert = 256,
                3 => bad.card = 1,
                4 => bad.expert = 1,
                _ => unreachable!(),
            }
            assert!(Plan::build(3, 0, 2, &[bad]).is_err());
        }
        assert!(Plan::build(3, 0, 2, &[good, good]).is_err());
        let mut same_slot = good;
        same_slot.expert = 8;
        assert!(Plan::build(3, 0, 2, &[good, same_slot]).is_err());
        let mut same_expert = good;
        same_expert.slot = 1;
        assert!(Plan::build(3, 0, 2, &[good, same_expert]).is_err());
    }

    #[test]
    fn inverse_scatter_keeps_the_original_ordered_f64_combine_bit_exact() {
        let owners: Vec<u8> = (0..8).collect();
        let picked: Vec<u32> = (0..8)
            .flat_map(|token| (0..8).map(move |slot| ((token * 17 + slot * 19) % 256) as u32))
            .collect();
        let original = MoeShardPlan::build(8, 0, 8, &picked, &[0.3125; 64], &owners)
            .unwrap()
            .with_tensor_layer(77);
        let mut before = vec![Vec::new(); 8];
        let mut restored = vec![Vec::new(); 8];
        for owner in 0..8u8 {
            let plan = Plan::from_moe(&original, owner).unwrap();
            assert_eq!(plan.tensor_layer(), 77);
            before[owner as usize] = original
                .cells(owner as u32)
                .iter()
                .map(|cell| {
                    (0..6144)
                        .map(|column| {
                            ((cell.token as usize * 17 + cell.slot as usize * 5 + column % 13) % 31)
                                as f32
                                * 0.0625
                                - 0.9375
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let packed: Vec<_> = plan
                .packed_to_cell()
                .iter()
                .map(|&index| before[owner as usize][index].clone())
                .collect();
            restored[owner as usize] = plan
                .cell_to_packed()
                .iter()
                .map(|&index| packed[index].clone())
                .collect();
        }
        let a = original.replay_combine(&before).unwrap();
        let b = original.replay_combine(&restored).unwrap();
        assert_eq!(a.len(), 8);
        for (left, right) in a.iter().zip(&b) {
            assert_eq!(
                left.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                right
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// One bounded expert-major tile; cell IDs still address the complete physical round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    tensor_layer: u32,
    owner: u8,
    packed_range: Range<usize>,
    counts: [usize; LOCAL_EXPERTS],
    offsets: [usize; LOCAL_EXPERTS + 1],
    packed_to_cell: Vec<usize>,
}
impl Tile {
    pub fn tensor_layer(&self) -> u32 {self.tensor_layer}
    pub fn owner(&self) -> u8 {self.owner}
    pub fn packed_range(&self) -> Range<usize> {self.packed_range.clone()}
    pub fn counts(&self) -> &[usize; LOCAL_EXPERTS] {&self.counts}
    pub fn packed_to_cell(&self) -> &[usize] {&self.packed_to_cell}
    pub fn rows(&self) -> usize {self.packed_to_cell.len()}
    fn problem(&self, local: usize, projection: Projection) -> Problem {
        Problem {tensor_layer: self.tensor_layer, expert: (local * CARDS + self.owner as usize) as u16,
            projection, input_rows: self.offsets[local]..self.offsets[local+1]}
    }
    pub fn gate_up_problems(&self) -> impl Iterator<Item=Problem> + '_ {
        (0..LOCAL_EXPERTS).flat_map(move |local| [self.problem(local,Projection::Gate),self.problem(local,Projection::Up)])
    }
    pub fn down_problems(&self) -> impl Iterator<Item=Problem> + '_ {
        (0..LOCAL_EXPERTS).map(move |local| self.problem(local,Projection::Down))
    }
}
impl Plan {
    /// Split packed rows, including a single expert crossing the tile boundary.
    /// The complete inverse map remains on the parent plan; no tile-local cell ID
    /// can accidentally substitute for the original physical output identity.
    pub fn tiles(&self, capacity: usize) -> Result<Vec<Tile>> {
        if capacity == 0 || capacity > 64 {return Err(error("tile capacity must be one through sixty-four rows"));}
        let mut tiles=Vec::new();
        for start in (0..self.physical_rows()).step_by(capacity) {
            let end=(start+capacity).min(self.physical_rows());
            let mut counts=[0;LOCAL_EXPERTS];
            let mut offsets=[0;LOCAL_EXPERTS+1];
            for local in 0..LOCAL_EXPERTS {
                counts[local]=end.min(self.offsets[local+1]).saturating_sub(start.max(self.offsets[local]));
                offsets[local+1]=offsets[local]+counts[local];
            }
            if offsets[LOCAL_EXPERTS] != end-start {return Err(error("tile expert coverage differs from the packed range"));}
            tiles.push(Tile {tensor_layer:self.tensor_layer,owner:self.owner,packed_range:start..end,
                counts,offsets,packed_to_cell:self.packed_to_cell[start..end].to_vec()});
        }
        Ok(tiles)
    }
}

#[cfg(test)]
mod tile_tests {
    use super::*;
    fn cells(tokens: u32, owner: u8) -> Vec<Cell> {
        (0..tokens).flat_map(|token| (0..8u8).map(move |slot|
            Cell {token,slot,expert:owner as u16+8*slot as u16,card:owner})).collect()
    }
    #[test]
    fn bounded_tiles_cover_every_original_cell_and_split_single_experts() {
        for tokens in [1,3,8,24,32,64,256,512] {
            for owner in 0..8 {
                let mut cells=cells(tokens,owner);cells.reverse();
                let plan=Plan::build(77,owner,tokens,&cells).unwrap();
                for capacity in [1,3,7,32,63,64] {
                    let tiles=plan.tiles(capacity).unwrap();
                    assert_eq!(tiles.len(),plan.physical_rows().div_ceil(capacity));
                    let joined:Vec<_>=tiles.iter().flat_map(|tile|tile.packed_to_cell().iter().copied()).collect();
                    assert_eq!(joined,plan.packed_to_cell());
                    let mut restored=vec![u32::MAX;cells.len()];
                    for tile in &tiles {
                        assert_eq!((tile.tensor_layer(),tile.owner()),(77,owner));
                        assert!((1..=capacity).contains(&tile.rows()));
                        assert_eq!(tile.packed_range().len(),tile.rows());
                        assert_eq!(tile.counts().iter().sum::<usize>(),tile.rows());
                        let down:Vec<_>=tile.down_problems().collect();
                        let gu:Vec<_>=tile.gate_up_problems().collect();
                        for (local,problem) in down.iter().enumerate() {
                            assert_eq!(problem.input_rows.len(),tile.counts()[local]);
                            assert_eq!(gu[2*local].input_rows,problem.input_rows);
                            assert_eq!(gu[2*local+1].input_rows,problem.input_rows);
                            for packed in problem.input_rows.clone() {
                                let cell=tile.packed_to_cell()[packed];
                                assert_eq!(cells[cell].expert,problem.expert);
                                assert_eq!(restored[cell],u32::MAX);
                                restored[cell]=(cell as u32).wrapping_mul(0x9e3779b9);
                            }
                        }
                    }
                    assert_eq!(restored,(0..cells.len() as u32).map(|v|v.wrapping_mul(0x9e3779b9)).collect::<Vec<_>>());
                }
            }
        }
        let empty=Plan::build(3,0,512,&[]).unwrap();
        assert!(empty.tiles(64).unwrap().is_empty());
        for bad in [0,65,4096,usize::MAX] {assert!(empty.tiles(bad).is_err());}
    }
    #[test]
    fn full_global_batch_tiled_scatter_preserves_ordered_f64_combine() {
        let tokens=512u32;
        let owners:Vec<_>=(0..tokens).map(|t|(t%8) as u8).collect();
        let picked:Vec<_>=(0..tokens).flat_map(|t|(0..8).map(move |slot|(t*17+slot*19)%256)).collect();
        let original=MoeShardPlan::build(8,0,tokens,&picked,&vec![0.3125;tokens as usize*8],&owners).unwrap().with_tensor_layer(77);
        let mut before=vec![Vec::new();8];let mut after=vec![Vec::new();8];
        for owner in 0..8u8 {
            let plan=Plan::from_moe(&original,owner).unwrap();
            before[owner as usize]=original.cells(owner as u32).iter().map(|cell|(0..6144).map(|column|
                (((cell.token as usize*17+cell.slot as usize*5+column%13)%31) as f32-15.)*0.0625).collect::<Vec<_>>()).collect();
            after[owner as usize]=vec![vec![f32::NAN;6144];plan.physical_rows()];
            for tile in plan.tiles(64).unwrap() {
                let packed:Vec<_>=tile.packed_to_cell().iter().map(|&cell|before[owner as usize][cell].clone()).collect();
                for (row,&cell) in tile.packed_to_cell().iter().enumerate() {after[owner as usize][cell].clone_from(&packed[row]);}
            }
        }
        let a=original.replay_combine(&before).unwrap();let b=original.replay_combine(&after).unwrap();
        assert_eq!(a.len(),tokens as usize);
        for (a,b) in a.iter().flatten().zip(b.iter().flatten()) {assert_eq!(a.to_bits(),b.to_bits());}
    }
}
