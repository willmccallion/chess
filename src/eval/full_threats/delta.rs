//! Which attacker-target relations a move creates and destroys, for incremental
//! `FullThreats` updates.
//!
//! The move is replayed as single-piece removals, placements and, for a capture, a
//! replacement on a lightweight copy of the position. Each step reports the threats of and
//! against the piece, plus the slider rays a removal opens or a placement closes. A
//! relation can still be both added and removed, as when a pawn steps between a rook and
//! the piece the rook saw through the pawn's square; the two changes cancel in the sums.

use super::{SfPiece, ThreatView, threat_tables};
use crate::eval::{Change, FeatureChanges, PositionView};
use crate::magics;
use crate::types::{Bitboard, Color, Move, Piece, PieceKind, StackVec, castling_rook_squares};

/// One attacker-target relation entering or leaving the position.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ThreatDelta {
    pub attacker: Piece,
    pub from: u8,
    pub attacked: Piece,
    pub to: u8,
    pub action: Change,
}

/// Bound on deltas per move; overflowing means the accumulator must be refreshed instead.
pub const MAX_THREAT_DELTAS: usize = 160;

#[derive(Clone, Default)]
pub struct ThreatDeltas {
    pub list: StackVec<ThreatDelta, MAX_THREAT_DELTAS>,
    pub overflowed: bool,
}

impl ThreatDeltas {
    pub const fn clear(&mut self) {
        self.list.clear();
        self.overflowed = false;
    }

    const fn push(&mut self, delta: ThreatDelta) {
        if self.list.len() < MAX_THREAT_DELTAS {
            self.list.push(delta);
        } else {
            self.overflowed = true;
        }
    }
}

const MAX_OVERLAY: usize = 4;

/// The position part-way through a move: piece bitboards plus the squares changed so far.
struct Replay<'b> {
    position: PositionView<'b>,
    piece_bb: [Bitboard; 13],
    occupied: Bitboard,
    overlay: [(u8, Piece); MAX_OVERLAY],
    overlay_len: usize,
}

const fn is_slider(piece: Piece) -> bool {
    matches!(
        piece.kind(),
        Some(PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen)
    )
}

/// The squares a rook and a bishop on one square reach, given the occupied squares.
struct Rays {
    rook: Bitboard,
    bishop: Bitboard,
}

impl Rays {
    fn from(sq: usize, occupied: Bitboard) -> Self {
        Self {
            rook: magics::get_rook_attacks(sq, occupied),
            bishop: magics::get_bishop_attacks(sq, occupied),
        }
    }

    /// Squares `piece` on this square attacks.
    fn reached_by(&self, piece: Piece, sq: usize) -> Bitboard {
        match piece.kind() {
            Some(PieceKind::Bishop) => self.bishop,
            Some(PieceKind::Rook) => self.rook,
            Some(PieceKind::Queen) => self.rook | self.bishop,
            _ => attacks_of(piece, sq, 0),
        }
    }
}

fn attacks_of(piece: Piece, sq: usize, occupied: Bitboard) -> Bitboard {
    match piece {
        Piece::WP => magics::WHITE_PAWN_ATTACKS[sq],
        Piece::BP => magics::BLACK_PAWN_ATTACKS[sq],
        Piece::WN | Piece::BN => magics::knight_attacks_from(sq),
        Piece::WB | Piece::BB => magics::get_bishop_attacks(sq, occupied),
        Piece::WR | Piece::BR => magics::get_rook_attacks(sq, occupied),
        Piece::WQ | Piece::BQ => {
            magics::get_bishop_attacks(sq, occupied) | magics::get_rook_attacks(sq, occupied)
        }
        Piece::WK | Piece::BK => magics::king_attacks_from(sq),
        Piece::Empty => 0,
    }
}

impl<'b> Replay<'b> {
    const fn new(position: PositionView<'b>) -> Self {
        Self {
            position,
            piece_bb: *position.piece_bb,
            occupied: position.occupied,
            overlay: [(0, Piece::Empty); MAX_OVERLAY],
            overlay_len: 0,
        }
    }

    fn piece_at(&self, sq: usize) -> Piece {
        self.overlay[..self.overlay_len]
            .iter()
            .rev()
            .find(|&&(s, _)| usize::from(s) == sq)
            .map_or(self.position.piece_on[sq], |&(_, piece)| piece)
    }

    fn set(&mut self, sq: usize, piece: Piece) {
        let previous = self.piece_at(sq);
        let bit = 1u64 << sq;
        if !previous.is_empty() {
            self.piece_bb[previous.index()] &= !bit;
        }
        if piece.is_empty() {
            self.occupied &= !bit;
        } else {
            self.piece_bb[piece.index()] |= bit;
            self.occupied |= bit;
        }
        if let Some(entry) = self.overlay[..self.overlay_len]
            .iter_mut()
            .find(|(s, _)| usize::from(*s) == sq)
        {
            entry.1 = piece;
        } else {
            self.overlay[self.overlay_len] = (sq as u8, piece);
            self.overlay_len += 1;
        }
    }

    fn pieces(&self, list: &[Piece]) -> Bitboard {
        list.iter()
            .map(|p| self.piece_bb[p.index()])
            .fold(0, |acc, bb| acc | bb)
    }

    /// Pieces of either color attacking `sq`, whose rays reach `rays`.
    fn attackers_of(&self, sq: usize, rays: &Rays) -> Bitboard {
        (magics::knight_attacks_from(sq) & self.pieces(&[Piece::WN, Piece::BN]))
            | (magics::king_attacks_from(sq) & self.pieces(&[Piece::WK, Piece::BK]))
            | (magics::BLACK_PAWN_ATTACKS[sq] & self.piece_bb[Piece::WP.index()])
            | (magics::WHITE_PAWN_ATTACKS[sq] & self.piece_bb[Piece::BP.index()])
            | (rays.rook & self.pieces(&[Piece::WR, Piece::BR, Piece::WQ, Piece::BQ]))
            | (rays.bishop & self.pieces(&[Piece::WB, Piece::BB, Piece::WQ, Piece::BQ]))
    }

    /// The first piece behind `sq`, whose rays reach `rays`, on the line from the slider on
    /// `slider_sq`.
    fn piece_behind(&self, slider_sq: usize, sq: usize, rays: &Rays) -> Option<usize> {
        let line = crate::legality::line_through(slider_sq, sq);
        let behind = line & (rays.rook | rays.bishop) & self.occupied & !(1u64 << slider_sq);
        (behind != 0).then(|| behind.trailing_zeros() as usize)
    }

    /// Reports every relation involving the piece on `sq`: as added after placing it, or as
    /// removed before removing it, with the slider rays through `sq` opening or closing
    /// when its `occupancy` changes.
    fn report_piece(
        &self,
        sq: usize,
        change: Change,
        occupancy: Occupancy,
        out: &mut ThreatDeltas,
    ) {
        let piece = self.piece_at(sq);
        let rays = Rays::from(sq, self.occupied);
        let mut targets = rays.reached_by(piece, sq) & self.occupied;
        while targets != 0 {
            let to = targets.trailing_zeros() as usize;
            targets &= targets - 1;
            out.push(delta(piece, sq, self.piece_at(to), to, change));
        }

        let mut attackers = self.attackers_of(sq, &rays);
        while attackers != 0 {
            let from = attackers.trailing_zeros() as usize;
            attackers &= attackers - 1;
            let attacker = self.piece_at(from);
            out.push(delta(attacker, from, piece, sq, change));
            if occupancy == Occupancy::Changes
                && is_slider(attacker)
                && let Some(behind) = self.piece_behind(from, sq, &rays)
            {
                out.push(delta(
                    attacker,
                    from,
                    self.piece_at(behind),
                    behind,
                    change.opposite(),
                ));
            }
        }
    }

    fn remove(&mut self, sq: usize, out: &mut ThreatDeltas) {
        self.report_piece(sq, Change::Remove, Occupancy::Changes, out);
        self.set(sq, Piece::Empty);
    }

    fn put(&mut self, sq: usize, piece: Piece, out: &mut ThreatDeltas) {
        self.set(sq, piece);
        self.report_piece(sq, Change::Add, Occupancy::Changes, out);
    }

    /// Swaps the piece on `sq` for `piece`; the square stays occupied, so no ray through it
    /// opens or closes.
    fn replace(&mut self, sq: usize, piece: Piece, out: &mut ThreatDeltas) {
        self.report_piece(sq, Change::Remove, Occupancy::Stays, out);
        self.set(sq, piece);
        self.report_piece(sq, Change::Add, Occupancy::Stays, out);
    }
}

/// Whether a step changes whether its square is occupied.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Occupancy {
    Changes,
    Stays,
}

const fn delta(
    attacker: Piece,
    from: usize,
    attacked: Piece,
    to: usize,
    action: Change,
) -> ThreatDelta {
    ThreatDelta {
        attacker,
        from: from as u8,
        attacked,
        to: to as u8,
        action,
    }
}

/// Fills `out` with the threat changes `m` makes; `position` is the position before `m`.
pub fn record_move(position: PositionView, m: Move, out: &mut ThreatDeltas) {
    out.clear();
    let from = m.from.index();
    let to = m.to.index();
    let moving = position.piece_on[from];
    let turn = position.turn;
    let mut replay = Replay::new(position);

    let placed = m
        .promotion()
        .map_or(moving, |kind| Piece::from_kind(kind, turn));
    replay.remove(from, out);
    if m.is_en_passant() {
        let captured_sq = match turn {
            Color::White => to - 8,
            Color::Black => to + 8,
        };
        replay.remove(captured_sq, out);
        replay.put(to, placed, out);
    } else if m.is_capture() {
        replay.replace(to, placed, out);
    } else {
        replay.put(to, placed, out);
    }

    if m.is_castle() {
        let (rook_from, rook_to) = castling_rook_squares(from, to);
        let rook = replay.piece_at(rook_from);
        replay.remove(rook_from, out);
        replay.put(rook_to, rook, out);
    }
}

/// The input features `deltas` add and remove, seen from `perspective`, whose king is on
/// `king_sq`.
pub(crate) fn threat_feature_changes(
    deltas: &ThreatDeltas,
    perspective: Color,
    king_sq: usize,
    changes: &mut FeatureChanges<MAX_THREAT_DELTAS>,
) {
    changes.clear();
    let tables = threat_tables();
    let view = ThreatView::new(perspective, king_sq);
    for delta in deltas.list.as_slice() {
        let (Some(attacker), Some(attacked)) =
            (SfPiece::new(delta.attacker), SfPiece::new(delta.attacked))
        else {
            continue;
        };
        let from = usize::from(delta.from);
        let to = usize::from(delta.to);
        if let Some(feature) = tables.index(view, attacker, from, to, attacked) {
            changes.push(feature, delta.action);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::types::MoveList;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    type Relation = (Piece, u8, Piece, u8);

    fn relations(board: &Board) -> Vec<Relation> {
        let mut out = Vec::new();
        let mut pieces = board.all_pieces();
        while pieces != 0 {
            let from = pieces.trailing_zeros() as usize;
            pieces &= pieces - 1;
            let attacker = board.piece_on()[from];
            let mut targets = attacks_of(attacker, from, board.all_pieces()) & board.all_pieces();
            while targets != 0 {
                let to = targets.trailing_zeros() as usize;
                targets &= targets - 1;
                out.push((attacker, from as u8, board.piece_on()[to], to as u8));
            }
        }
        out.sort_unstable_by_key(|r| (r.0 as u8, r.1, r.2 as u8, r.3));
        out
    }

    fn apply(before: &[Relation], deltas: &ThreatDeltas) -> Vec<Relation> {
        let mut result = before.to_vec();
        for d in deltas.list.as_slice() {
            let relation = (d.attacker, d.from, d.attacked, d.to);
            if d.action == Change::Add {
                result.push(relation);
            } else {
                let position = result
                    .iter()
                    .position(|r| *r == relation)
                    .unwrap_or_else(|| panic!("removed missing relation {relation:?}"));
                result.swap_remove(position);
            }
        }
        result.sort_unstable_by_key(|r| (r.0 as u8, r.1, r.2 as u8, r.3));
        result
    }

    #[test]
    fn deltas_turn_the_old_threats_into_the_new_ones() {
        let starts = [
            crate::types::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ];
        let mut rng = StdRng::seed_from_u64(7);
        let mut checked = 0;
        let (mut castles, mut en_passants, mut promotions) = (0, 0, 0);
        for fen in starts {
            for _game in 0..40 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ply in 0..120 {
                    let mut moves = MoveList::new();
                    board.generate_legal_moves(&mut moves);
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves.get(rng.gen_range(0..moves.len()));

                    castles += usize::from(m.is_castle());
                    en_passants += usize::from(m.is_en_passant());
                    promotions += usize::from(m.promotion().is_some());
                    let before = relations(&board);
                    let mut deltas = ThreatDeltas::default();
                    record_move(board.position_view(), m, &mut deltas);
                    board.make_move(m);

                    assert!(!deltas.overflowed);
                    assert_eq!(
                        apply(&before, &deltas),
                        relations(&board),
                        "{m:?} -> {}",
                        board.to_fen()
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000);
        assert!(
            castles > 0 && en_passants > 0 && promotions > 0,
            "{castles} {en_passants} {promotions}"
        );
    }
}
