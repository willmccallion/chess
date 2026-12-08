//! Threat inputs: one feature per piece an enemy piece attacks, indexed like the piece
//! inputs and mirrored with them, after the piece inputs. They change on most moves, so
//! they are computed for each evaluation rather than kept on the accumulator stack.

use super::accumulator::KingView;
use super::network::{Column, KING_BUCKETS, Network, PIECE_SQUARE_INPUTS};
use crate::eval::PositionView;
use crate::eval::simd::update_rows_from;
use crate::magics;
use crate::types::{Bitboard, Color, Piece, PieceKind, StackVec};

/// Where the threat inputs start, after every king bucket's piece inputs.
pub const THREAT_OFFSET: usize = PIECE_SQUARE_INPUTS * KING_BUCKETS;
/// One input per owner, kind and square, as for the piece inputs.
pub const THREAT_INPUTS: usize = PIECE_SQUARE_INPUTS;
/// A FEN can hold more pieces than a game, but never more than one per square.
pub const MAX_THREATS: usize = 64;

const KINDS: [PieceKind; 6] = [
    PieceKind::Pawn,
    PieceKind::Knight,
    PieceKind::Bishop,
    PieceKind::Rook,
    PieceKind::Queen,
    PieceKind::King,
];

/// Squares one side attacks, from its pieces' squares by kind (pawns first) and every
/// occupied square. `pawns_capture_as` sets which way its pawns capture.
pub fn attacks(pieces: &[Bitboard; 6], pawns_capture_as: Color, occupied: Bitboard) -> Bitboard {
    let mut attacked = 0;
    for kind in KINDS {
        let mut squares = pieces[kind as usize];
        while squares != 0 {
            let square = squares.trailing_zeros() as usize;
            squares &= squares - 1;
            attacked |= piece_attacks(kind, pawns_capture_as, square, occupied);
        }
    }
    attacked
}

fn piece_attacks(kind: PieceKind, side: Color, square: usize, occupied: Bitboard) -> Bitboard {
    match kind {
        PieceKind::Pawn => match side {
            Color::White => magics::WHITE_PAWN_ATTACKS[square],
            Color::Black => magics::BLACK_PAWN_ATTACKS[square],
        },
        PieceKind::Knight => magics::knight_attacks_from(square),
        PieceKind::Bishop => magics::get_bishop_attacks(square, occupied),
        PieceKind::Rook => magics::get_rook_attacks(square, occupied),
        PieceKind::Queen => {
            magics::get_bishop_attacks(square, occupied)
                | magics::get_rook_attacks(square, occupied)
        }
        PieceKind::King => magics::king_attacks_from(square),
    }
}

/// The threat input for `owner`'s `kind` on `square` being attacked, seen from `perspective`.
pub(super) const fn threat_index(
    perspective: Color,
    view: KingView,
    owner: Color,
    kind: PieceKind,
    square: usize,
) -> usize {
    THREAT_OFFSET + view.mirrored_feature(perspective, owner, kind, square)
}

fn pieces_of(position: PositionView, color: Color) -> [Bitboard; 6] {
    KINDS.map(|kind| position.piece_bb[Piece::from_kind(kind, color).index()])
}

/// Squares of each side's pieces that the other side attacks, indexed by owner.
fn attacked_pieces(position: PositionView) -> [Bitboard; 2] {
    let white = pieces_of(position, Color::White);
    let black = pieces_of(position, Color::Black);
    let white_attacks = attacks(&white, Color::White, position.occupied);
    let black_attacks = attacks(&black, Color::Black, position.occupied);
    let all = |pieces: [Bitboard; 6]| pieces.iter().fold(0, |union, &bb| union | bb);
    [all(white) & black_attacks, all(black) & white_attacks]
}

/// Threat inputs active in `position` from `perspective`.
pub fn active_threats(position: PositionView, perspective: Color) -> StackVec<usize, MAX_THREATS> {
    let view = KingView::of(position, perspective);
    threat_features(position, perspective, view, &attacked_pieces(position))
}

/// `pieces` (the stack's accumulators, indexed by perspective) plus the threat inputs
/// active in `position`, written to `out`.
pub(super) fn add_threats(
    net: &Network,
    position: PositionView,
    pieces: &[Column; 2],
    out: &mut [Column; 2],
) {
    let attacked = attacked_pieces(position);
    for perspective in [Color::White, Color::Black] {
        let side = perspective as usize;
        let view = KingView::of(position, perspective);
        let threats = threat_features(position, perspective, view, &attacked);
        update_rows_from(
            &pieces[side].0,
            &mut out[side].0,
            net.feature_weights(),
            threats.as_slice(),
            &[],
        );
    }
}

fn threat_features(
    position: PositionView,
    perspective: Color,
    view: KingView,
    attacked: &[Bitboard; 2],
) -> StackVec<usize, MAX_THREATS> {
    let mut features = StackVec::default();
    for owner in [Color::White, Color::Black] {
        let mut attacked = attacked[owner as usize];
        while attacked != 0 {
            let square = attacked.trailing_zeros() as usize;
            attacked &= attacked - 1;
            if let Some(kind) = position.piece_on[square].kind() {
                features.push(threat_index(perspective, view, owner, kind, square));
            }
        }
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    fn threats_of(fen: &str, perspective: Color) -> Vec<usize> {
        let board = Board::from_fen(fen).unwrap();
        let mut features = active_threats(board.position_view(), perspective)
            .as_slice()
            .to_vec();
        features.sort_unstable();
        features
    }

    #[test]
    fn a_knight_a_pawn_attacks_is_the_only_threat() {
        // White king a1, black king a8, white knight d4, black pawn e5 attacking it.
        let fen = "k7/8/8/4p3/3N4/8/8/K7 w - - 0 1";
        let view = KingView::new(Color::White, 0);

        let features = threats_of(fen, Color::White);

        let knight_d4 = threat_index(Color::White, view, Color::White, PieceKind::Knight, 27);
        let pawn_e5 = threat_index(Color::White, view, Color::Black, PieceKind::Pawn, 36);
        // The knight on d4 attacks e6 and c6, not e5, so only the knight is threatened.
        assert_eq!(features, [knight_d4]);
        assert_ne!(knight_d4, pawn_e5);
    }

    #[test]
    fn a_slider_stops_at_the_first_piece_in_its_way() {
        // The white rook on a2 sees the black knight on a5 but not the black queen on a6.
        let fen = "7k/8/q7/n7/8/8/R7/7K w - - 0 1";
        let view = KingView::new(Color::White, 7);

        let features = threats_of(fen, Color::White);

        let knight_a5 = threat_index(Color::White, view, Color::Black, PieceKind::Knight, 32);
        assert!(features.contains(&knight_a5), "{features:?}");
        let queen_a6 = threat_index(Color::White, view, Color::Black, PieceKind::Queen, 40);
        assert!(!features.contains(&queen_a6), "{features:?}");
    }

    #[test]
    fn both_perspectives_see_the_same_threats() {
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";

        let white = threats_of(fen, Color::White).len();
        let black = threats_of(fen, Color::Black).len();

        assert_eq!(white, black);
        assert!(white > 0);
    }

    #[test]
    fn the_threat_inputs_come_after_every_piece_input() {
        let view = KingView::new(Color::White, 0);

        let first = threat_index(Color::White, view, Color::White, PieceKind::Pawn, 0);

        assert_eq!(first, THREAT_OFFSET);
    }
}
