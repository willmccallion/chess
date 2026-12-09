//! Threat inputs: one feature per hanging piece, one an enemy piece attacks while nothing
//! defends it or while a cheaper piece attacks it, indexed like the piece inputs and
//! mirrored with them, after the piece inputs. They change on most moves, so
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

/// Files a and h, which pawn captures must not wrap across.
const FILE_A: Bitboard = 0x0101_0101_0101_0101;
const FILE_H: Bitboard = 0x8080_8080_8080_8080;

/// One side's pieces: their squares by kind, pawns first, and which way its pawns capture.
pub struct Army {
    pub pieces: [Bitboard; 6],
    pub pawns_capture_as: Color,
}

impl Army {
    /// Squares this army attacks with each kind of piece, given every occupied square.
    fn attacks_by_kind(&self, occupied: Bitboard) -> [Bitboard; 6] {
        KINDS.map(|kind| {
            let squares = self.pieces[kind as usize];
            if kind == PieceKind::Pawn {
                return pawn_attacks(squares, self.pawns_capture_as);
            }
            squares_of(squares).fold(0, |attacked, square| {
                attacked | piece_attacks(kind, square, occupied)
            })
        })
    }
}

/// Squares of each army's pieces, other than its king, that hang to the other: attacked
/// and undefended, or attacked by a cheaper piece.
pub fn hanging(first: &Army, second: &Army, occupied: Bitboard) -> [Bitboard; 2] {
    let first_attacks = first.attacks_by_kind(occupied);
    let second_attacks = second.attacks_by_kind(occupied);
    [
        hanging_to(first, &first_attacks, &second_attacks),
        hanging_to(second, &second_attacks, &first_attacks),
    ]
}

/// `own`'s pieces that hang, given the squares each side attacks by kind of piece.
fn hanging_to(own: &Army, own_attacks: &[Bitboard; 6], enemy_attacks: &[Bitboard; 6]) -> Bitboard {
    let union = |attacks: &[Bitboard; 6]| attacks.iter().fold(0, |all, &bb| all | bb);
    let undefended = union(enemy_attacks) & !union(own_attacks);
    let [pawns, knights, bishops, rooks, ..] = *enemy_attacks;
    let by_minors = pawns | knights | bishops;
    let by_cheaper = [0, pawns, pawns, by_minors, by_minors | rooks];
    own.pieces
        .iter()
        .zip(by_cheaper)
        .fold(0, |hung, (&victims, cheaper)| {
            hung | victims & (undefended | cheaper)
        })
}

/// Squares `pawns` of `side` attack, all at once.
const fn pawn_attacks(pawns: Bitboard, side: Color) -> Bitboard {
    match side {
        Color::White => (pawns << 7 & !FILE_H) | (pawns << 9 & !FILE_A),
        Color::Black => (pawns >> 9 & !FILE_H) | (pawns >> 7 & !FILE_A),
    }
}

fn squares_of(mut squares: Bitboard) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if squares == 0 {
            return None;
        }
        let square = squares.trailing_zeros() as usize;
        squares &= squares - 1;
        Some(square)
    })
}

/// Squares a piece of `kind` other than a pawn attacks from `square`.
fn piece_attacks(kind: PieceKind, square: usize, occupied: Bitboard) -> Bitboard {
    match kind {
        PieceKind::Pawn => 0,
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

fn army_of(position: PositionView, color: Color) -> Army {
    Army {
        pieces: KINDS.map(|kind| position.piece_bb[Piece::from_kind(kind, color).index()]),
        pawns_capture_as: color,
    }
}

/// Squares of each side's hanging pieces, indexed by owner.
fn hanging_pieces(position: PositionView) -> [Bitboard; 2] {
    let white = army_of(position, Color::White);
    let black = army_of(position, Color::Black);
    hanging(&white, &black, position.occupied)
}

/// Threat inputs active in `position` from `perspective`.
pub fn active_threats(position: PositionView, perspective: Color) -> StackVec<usize, MAX_THREATS> {
    let view = KingView::of(position, perspective);
    threat_features(position, perspective, view, &hanging_pieces(position))
}

/// `pieces` (the stack's accumulators, indexed by perspective) plus the threat inputs
/// active in `position`, written to `out`.
pub(super) fn add_threats(
    net: &Network,
    position: PositionView,
    pieces: &[Column; 2],
    out: &mut [Column; 2],
) {
    let attacked = hanging_pieces(position);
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
        for square in squares_of(attacked[owner as usize]) {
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
    fn a_piece_attacked_by_a_cheaper_one_hangs_even_when_defended() {
        // White knight d4, defended by the pawn on c3, attacked by the black pawn on e5.
        let fen = "k7/8/8/4p3/3N4/2P5/8/K7 w - - 0 1";
        let view = KingView::new(Color::White, 0);

        let features = threats_of(fen, Color::White);

        let knight_d4 = threat_index(Color::White, view, Color::White, PieceKind::Knight, 27);
        assert_eq!(features, [knight_d4]);
    }

    #[test]
    fn a_defended_piece_attacked_by_a_dearer_one_does_not_hang() {
        // The white rook on a2 attacks the black knight on a5, which the queen on a6 defends.
        let fen = "7k/8/q7/n7/8/8/R7/7K w - - 0 1";

        let features = threats_of(fen, Color::White);

        assert_eq!(features, []);
    }

    #[test]
    fn an_undefended_attacked_piece_hangs_and_a_slider_stops_at_it() {
        // The white rook on a2 sees the undefended black knight on a5, not the bishop behind it.
        let fen = "7k/8/b7/n7/8/8/R7/7K w - - 0 1";
        let view = KingView::new(Color::White, 7);

        let features = threats_of(fen, Color::White);

        let knight_a5 = threat_index(Color::White, view, Color::Black, PieceKind::Knight, 32);
        assert_eq!(features, [knight_a5]);
    }

    #[test]
    fn a_king_never_hangs() {
        // The black rook on e8 checks the white king on e1, which nothing defends.
        let fen = "k3r3/8/8/8/8/8/8/4K3 w - - 0 1";

        let features = threats_of(fen, Color::White);

        assert_eq!(features, []);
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
