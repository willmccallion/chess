//! `HalfKAv2_hm` piece-square input indices.

use super::arch::PSQ_DIMENSIONS;
use crate::eval::PositionView;
use crate::eval::full_threats::{SfPiece, sf_piece_on, vertical_flip};
use crate::types::{Color, PieceKind};

const PS_KING: usize = 10 * 64;
const PS_NB: usize = 11 * 64;

/// Mirror files so the king stands on files e..h.
const fn psq_orientation(king_sq: usize) -> usize {
    if king_sq % 8 < 4 { 7 } else { 0 }
}

const fn king_bucket(king_sq: usize) -> usize {
    let file = king_sq % 8;
    let rank = king_sq / 8;
    4 * (7 - rank) + if file < 4 { file } else { 7 - file }
}

/// `HalfKAv2_hm` feature of `piece` on `sq` seen by `perspective`, whose king is on `king_sq`.
pub fn psq_index(perspective: Color, sq: usize, piece: SfPiece, king_sq: usize) -> usize {
    let flip = vertical_flip(perspective);
    let piece_base = if piece.kind_index() == PieceKind::King as usize {
        PS_KING
    } else {
        let theirs = piece.is_black() != (perspective == Color::Black);
        piece.kind_index() * 128 + usize::from(theirs) * 64
    };
    let index =
        (sq ^ psq_orientation(king_sq) ^ flip) + piece_base + king_bucket(king_sq ^ flip) * PS_NB;
    debug_assert!(index < PSQ_DIMENSIONS);
    index
}

/// Every active `HalfKAv2_hm` feature of `perspective`.
pub fn active_psq_features(position: PositionView, perspective: Color, out: &mut Vec<usize>) {
    let king_sq = position.king_square(perspective);
    let mut occupied = position.occupied;
    while occupied != 0 {
        let sq = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        if let Some(piece) = sf_piece_on(position, sq) {
            out.push(psq_index(perspective, sq, piece, king_sq));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::types::START_FEN;

    #[test]
    fn piece_square_features_are_unique_and_in_range() {
        let board = Board::from_fen(START_FEN).unwrap();
        for perspective in [Color::White, Color::Black] {
            let mut features = Vec::new();
            active_psq_features(board.position_view(), perspective, &mut features);

            let mut sorted = features.clone();
            sorted.sort_unstable();
            sorted.dedup();

            assert_eq!(sorted.len(), 32);
            assert!(features.iter().all(|&f| f < PSQ_DIMENSIONS));
        }
    }

    #[test]
    fn start_position_pieces_look_the_same_from_both_sides() {
        let board = Board::from_fen(START_FEN).unwrap();
        let mut white = Vec::new();
        let mut black = Vec::new();

        active_psq_features(board.position_view(), Color::White, &mut white);
        active_psq_features(board.position_view(), Color::Black, &mut black);
        white.sort_unstable();
        black.sort_unstable();

        assert_eq!(white, black);
    }
}
