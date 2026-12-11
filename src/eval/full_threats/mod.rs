//! `FullThreats` inputs, one per attacker-target pair, as Stockfish 18's network
//! defines them, and the pairs each move creates and destroys.

pub mod delta;

use crate::eval::PositionView;
use crate::magics;
use crate::types::{Bitboard, Color, Piece};
use std::sync::OnceLock;

/// Every attacker-target pair that is an input.
pub const THREAT_DIMENSIONS: usize = 79_856;

/// Stockfish's piece code: kind 1..=6, plus 8 for black.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SfPiece(u8);

const SF_PIECE_CODES: usize = 16;
const COLOR_BIT: u8 = 8;

/// Stockfish's code for each piece, by `Piece::index`: White's 1 to 6, Black's 9 to 14.
const CODES: [Option<SfPiece>; 13] = {
    let mut codes = [None; 13];
    let mut index = 1;
    while index < 13 {
        let black = (index > 6) as u8;
        codes[index] = Some(SfPiece(index as u8 + black * (COLOR_BIT - 6)));
        index += 1;
    }
    codes
};

impl SfPiece {
    pub const fn new(piece: Piece) -> Option<Self> {
        CODES[piece.index()]
    }

    pub const fn kind_index(self) -> usize {
        (self.0 & 7) as usize - 1
    }

    pub const fn is_black(self) -> bool {
        self.0 & COLOR_BIT != 0
    }
}

pub const fn vertical_flip(perspective: Color) -> usize {
    match perspective {
        Color::White => 0,
        Color::Black => 56,
    }
}

/// Attack targets per Stockfish piece code: pawn 6, knight 12, bishop 10, rook 10, queen 12, king 8.
const VALID_TARGETS: [usize; 6] = [6, 12, 10, 10, 12, 8];

/// `[attacker kind][target kind]` slot among the attacker's targets; `None` is never a feature.
const TARGET_SLOT: [[Option<usize>; 6]; 6] = [
    [Some(0), Some(1), None, Some(2), None, None],
    [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)],
    [Some(0), Some(1), Some(2), Some(3), None, Some(4)],
    [Some(0), Some(1), Some(2), Some(3), None, Some(4)],
    [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)],
    [Some(0), Some(1), Some(2), Some(3), None, None],
];

const ALL_SF_PIECES: [u8; 12] = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14];

/// Squares a piece attacks from `from` on an empty board.
fn pseudo_attacks(piece: SfPiece, from: usize) -> Bitboard {
    match piece.kind_index() {
        0 if piece.is_black() => magics::BLACK_PAWN_ATTACKS[from],
        0 => magics::WHITE_PAWN_ATTACKS[from],
        1 => magics::knight_attacks_from(from),
        2 => magics::get_bishop_attacks(from, 0),
        3 => magics::get_rook_attacks(from, 0),
        4 => magics::get_bishop_attacks(from, 0) | magics::get_rook_attacks(from, 0),
        _ => magics::king_attacks_from(from),
    }
}

struct ThreatTables {
    /// `[attacker][attacked][from < to]`; `THREAT_DIMENSIONS` marks a pair that is not a feature.
    pair_base: [[[u32; 2]; SF_PIECE_CODES]; SF_PIECE_CODES],
    /// `[attacker][from]`
    from_offset: [[u32; 64]; SF_PIECE_CODES],
    /// `[attacker][from][to]`: rank of `to` among the attacked squares.
    target_rank: Vec<[[u8; 64]; 64]>,
    total_features: usize,
}

static THREAT_TABLES: OnceLock<Box<ThreatTables>> = OnceLock::new();

fn threat_tables() -> &'static ThreatTables {
    THREAT_TABLES.get_or_init(build_threat_tables)
}

fn build_threat_tables() -> Box<ThreatTables> {
    let mut tables = Box::new(ThreatTables {
        pair_base: [[[THREAT_DIMENSIONS as u32; 2]; SF_PIECE_CODES]; SF_PIECE_CODES],
        from_offset: [[0; 64]; SF_PIECE_CODES],
        target_rank: vec![[[0; 64]; 64]; SF_PIECE_CODES],
        total_features: 0,
    });

    let mut squares_per_piece = [0usize; SF_PIECE_CODES];
    let mut piece_base = [0usize; SF_PIECE_CODES];
    let mut running = 0;
    for code in ALL_SF_PIECES {
        let piece = SfPiece(code);
        let mut cumulative = 0;
        for from in 0..64 {
            tables.from_offset[code as usize][from] = cumulative as u32;
            let is_pawn = piece.kind_index() == 0;
            if !is_pawn || (8..56).contains(&from) {
                cumulative += pseudo_attacks(piece, from).count_ones() as usize;
            }
        }
        squares_per_piece[code as usize] = cumulative;
        piece_base[code as usize] = running;
        running += VALID_TARGETS[piece.kind_index()] * cumulative;
    }
    tables.total_features = running;

    for attacker_code in ALL_SF_PIECES {
        let attacker = SfPiece(attacker_code);
        for attacked_code in ALL_SF_PIECES {
            let attacked = SfPiece(attacked_code);
            let enemy = attacker.is_black() != attacked.is_black();
            let same_kind = attacker.kind_index() == attacked.kind_index();
            let semi_excluded = same_kind && (enemy || attacker.kind_index() != 0);
            let Some(slot) = TARGET_SLOT[attacker.kind_index()][attacked.kind_index()] else {
                continue;
            };
            let color_offset =
                usize::from(attacked.is_black()) * (VALID_TARGETS[attacker.kind_index()] / 2);
            let feature = piece_base[attacker_code as usize]
                + (color_offset + slot) * squares_per_piece[attacker_code as usize];
            let entry = &mut tables.pair_base[attacker_code as usize][attacked_code as usize];
            entry[0] = feature as u32;
            if !semi_excluded {
                entry[1] = feature as u32;
            }
        }

        for from in 0..64 {
            let attacks = pseudo_attacks(attacker, from);
            for to in 0..64 {
                let below = if to == 0 { 0 } else { (1u64 << to) - 1 };
                tables.target_rank[attacker_code as usize][from][to] =
                    (below & attacks).count_ones() as u8;
            }
        }
    }
    tables
}

/// Mirror files so the king stands on files a..d.
const fn threat_orientation(king_sq: usize) -> usize {
    if king_sq % 8 < 4 { 0 } else { 7 }
}

/// How one perspective numbers threat features: files mirrored for its king's half of the
/// board, and ranks and colours flipped for Black.
#[derive(Clone, Copy)]
struct ThreatView {
    orientation: usize,
    color_flip: u8,
}

impl ThreatView {
    const fn new(perspective: Color, king_sq: usize) -> Self {
        Self {
            orientation: threat_orientation(king_sq) ^ vertical_flip(perspective),
            color_flip: match perspective {
                Color::White => 0,
                Color::Black => COLOR_BIT,
            },
        }
    }
}

impl ThreatTables {
    /// `FullThreats` feature for `attacker` on `from` hitting `attacked` on `to`, seen
    /// with `view`, or `None` if the pair is not an input of the network.
    fn index(
        &self,
        view: ThreatView,
        attacker: SfPiece,
        from: usize,
        to: usize,
        attacked: SfPiece,
    ) -> Option<usize> {
        // The masks change no value but let the compiler drop most bounds checks.
        let from = (from ^ view.orientation) & 63;
        let to = (to ^ view.orientation) & 63;
        let attacker = usize::from((attacker.0 ^ view.color_flip) & 15);
        let attacked = usize::from((attacked.0 ^ view.color_flip) & 15);
        let index = self.pair_base[attacker][attacked][usize::from(from < to)] as usize
            + self.from_offset[attacker][from] as usize
            + self.target_rank[attacker][from][to] as usize;
        (index < THREAT_DIMENSIONS).then_some(index)
    }
}

pub const fn sf_piece_on(position: PositionView, sq: usize) -> Option<SfPiece> {
    SfPiece::new(position.piece_on[sq])
}

/// Squares attacked by the piece on `from`, given `occupied`.
pub fn attacks_from(piece: SfPiece, from: usize, occupied: Bitboard) -> Bitboard {
    match piece.kind_index() {
        2 => magics::get_bishop_attacks(from, occupied),
        3 => magics::get_rook_attacks(from, occupied),
        4 => magics::get_bishop_attacks(from, occupied) | magics::get_rook_attacks(from, occupied),
        _ => pseudo_attacks(piece, from),
    }
}

/// Every active `FullThreats` feature of `perspective`.
pub fn active_threat_features(position: PositionView, perspective: Color, out: &mut Vec<usize>) {
    let tables = threat_tables();
    let view = ThreatView::new(perspective, position.king_square(perspective));
    let occupied = position.occupied;
    let mut pieces = occupied;
    while pieces != 0 {
        let from = pieces.trailing_zeros() as usize;
        pieces &= pieces - 1;
        let Some(attacker) = sf_piece_on(position, from) else {
            continue;
        };
        let mut targets = attacks_from(attacker, from, occupied) & occupied;
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            let Some(attacked) = sf_piece_on(position, to) else {
                continue;
            };
            if let Some(index) = tables.index(view, attacker, from, to, attacked) {
                out.push(index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::types::START_FEN;

    #[test]
    fn start_position_threats_look_the_same_from_both_sides() {
        let board = Board::from_fen(START_FEN).unwrap();
        let mut white = Vec::new();
        let mut black = Vec::new();

        active_threat_features(board.position_view(), Color::White, &mut white);
        active_threat_features(board.position_view(), Color::Black, &mut black);
        white.sort_unstable();
        black.sort_unstable();

        assert_eq!(white, black);
    }

    #[test]
    fn piece_codes_are_stockfishs() {
        for piece in Piece::ALL {
            let (Some(kind), Some(color)) = (piece.kind(), piece.color()) else {
                unreachable!("every listed piece has a kind and colour");
            };

            let code = SfPiece::new(piece);

            assert_eq!(
                code,
                Some(SfPiece(kind as u8 + 1 + COLOR_BIT * color as u8))
            );
        }
        assert_eq!(SfPiece::new(Piece::Empty), None);
    }

    #[test]
    fn threat_tables_partition_exactly_the_network_inputs() {
        assert_eq!(threat_tables().total_features, THREAT_DIMENSIONS);
    }
}
