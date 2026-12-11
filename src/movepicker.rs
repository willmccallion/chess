use crate::board::Board;
use crate::history::{ContinuationKey, Histories, captured_kind};
use crate::magics;
use crate::see::{PIECE_VALUES, see, see_ge};
use crate::types::{
    Bitboard, Centipawns, Color, MAX_MOVES, Move, MoveList, Piece, PieceKind, Square, StackVec,
};

const MAX_BAD_CAPTURES: usize = 64;
const MVV_SCALE: i32 = 8;
const QUEEN_THREAT_BONUS: i32 = 20_000;
const ROOK_THREAT_BONUS: i32 = 10_000;
const MINOR_THREAT_BONUS: i32 = 6_000;
const CHECK_BONUS: i32 = 6_000;

/// Squares the opponent attacks with cheap pieces, and squares that check their king.
struct QuietThreats {
    by_pawn: Bitboard,
    /// Attacked by a pawn or minor piece.
    by_minor: Bitboard,
    /// Attacked by a pawn, minor piece or rook.
    by_rook: Bitboard,
    checks: [Bitboard; 6],
}

fn attacks_of(board: &Board, kind: PieceKind, color: Color) -> Bitboard {
    let mut pieces = board.piece_bb()[Piece::from_kind(kind, color).index()];
    let mut attacks = 0;
    while pieces != 0 {
        let sq = pieces.trailing_zeros() as usize;
        pieces &= pieces - 1;
        attacks |= match kind {
            PieceKind::Pawn if color == Color::White => magics::WHITE_PAWN_ATTACKS[sq],
            PieceKind::Pawn => magics::BLACK_PAWN_ATTACKS[sq],
            PieceKind::Knight => magics::knight_attacks_from(sq),
            PieceKind::Bishop => magics::get_bishop_attacks(sq, board.all_pieces()),
            PieceKind::Rook => magics::get_rook_attacks(sq, board.all_pieces()),
            PieceKind::Queen | PieceKind::King => 0,
        };
    }
    attacks
}

/// The squares from which each kind of piece of the side to move would
/// check the king on `king`, indexed by `PieceKind`.
fn checking_squares(board: &Board, king: Square) -> [Bitboard; 6] {
    let king_sq = king.index();
    let pawn_checks = match board.turn() {
        Color::White => magics::BLACK_PAWN_ATTACKS[king_sq],
        Color::Black => magics::WHITE_PAWN_ATTACKS[king_sq],
    };
    let bishop_checks = magics::get_bishop_attacks(king_sq, board.all_pieces());
    let rook_checks = magics::get_rook_attacks(king_sq, board.all_pieces());
    let mut checks = [0; 6];
    checks[PieceKind::Pawn as usize] = pawn_checks;
    checks[PieceKind::Knight as usize] = magics::knight_attacks_from(king_sq);
    checks[PieceKind::Bishop as usize] = bishop_checks;
    checks[PieceKind::Rook as usize] = rook_checks;
    checks[PieceKind::Queen as usize] = bishop_checks | rook_checks;
    checks
}

impl QuietThreats {
    fn new(board: &Board) -> Self {
        let them = board.turn().other();
        let by_pawn = attacks_of(board, PieceKind::Pawn, them);
        let by_minor = by_pawn
            | attacks_of(board, PieceKind::Knight, them)
            | attacks_of(board, PieceKind::Bishop, them);
        let by_rook = by_minor | attacks_of(board, PieceKind::Rook, them);

        let checks = board
            .king_square(them)
            .map_or([0; 6], |king| checking_squares(board, king));
        Self {
            by_pawn,
            by_minor,
            by_rook,
            checks,
        }
    }

    /// Rewards moving a piece out of attack by a cheaper one and giving check;
    /// penalizes moving into such an attack.
    const fn adjustment(&self, kind: PieceKind, m: Move) -> i32 {
        let (from, to) = (m.from.bb(), m.to.bb());
        let (danger, bonus) = match kind {
            PieceKind::Queen => (self.by_rook, QUEEN_THREAT_BONUS),
            PieceKind::Rook => (self.by_minor, ROOK_THREAT_BONUS),
            PieceKind::Knight | PieceKind::Bishop => (self.by_pawn, MINOR_THREAT_BONUS),
            PieceKind::Pawn | PieceKind::King => (0, 0),
        };
        let escape = if danger & from != 0 && danger & to == 0 {
            bonus
        } else {
            0
        };
        let blunder = if danger & to != 0 { bonus } else { 0 };
        let check = if self.checks[kind as usize] & to != 0 {
            CHECK_BONUS
        } else {
            0
        };
        escape - blunder + check
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    TtMove,
    GenCaptures,
    GoodCaptures,
    /// The `i`th of the killers and counter-move.
    Special(usize),
    GenQuiets,
    Quiets,
    BadCaptures,
    Done,
}

impl Stage {
    const fn is_quiet_stage(self) -> bool {
        matches!(self, Self::Special(_) | Self::GenQuiets | Self::Quiets)
    }
}

/// History tables and the continuation keys of the previous plies, for scoring moves.
pub struct OrderingContext<'a> {
    pub histories: &'a Histories,
    pub continuations: [Option<ContinuationKey>; 2],
}

impl OrderingContext<'_> {
    fn quiet_score(&self, board: &Board, threats: &QuietThreats, m: Move) -> i32 {
        let piece = board.piece_on()[m.from.index()];
        let threat = piece.kind().map_or(0, |kind| threats.adjustment(kind, m));
        self.histories
            .quiet_history(board.turn(), piece, m, &self.continuations)
            + threat
    }

    fn capture_score(&self, board: &Board, m: Move) -> i32 {
        let promotion_value = match m.promotion() {
            Some(PieceKind::Queen) => PIECE_VALUES[PieceKind::Queen as usize].get(),
            _ => 0,
        };
        let piece = board.piece_on()[m.from.index()];
        let victim_score = captured_kind(board.piece_on()[m.to.index()], m).map_or(0, |victim| {
            MVV_SCALE * PIECE_VALUES[victim as usize].get()
                + self.histories.capture(piece, m.to, victim)
        });
        victim_score + MVV_SCALE * promotion_value
    }
}

/// Index of the highest-scoring entry in `scores[start..]`, the first of any tie.
fn best_index_from(scores: &[i32], start: usize) -> usize {
    let mut best = start;
    let mut best_score = scores[start];
    for (i, &score) in scores.iter().enumerate().skip(start + 1) {
        // Selects rather than branches: which move scores best is too random to predict.
        let is_better = score > best_score;
        best = if is_better { i } else { best };
        best_score = if is_better { score } else { best_score };
    }
    best
}

/// Moves with ordering scores, handed out best first by selection sort.
pub struct ScoredMoves {
    moves: MoveList,
    scores: StackVec<i32, MAX_MOVES>,
    next: usize,
}

impl ScoredMoves {
    pub fn new() -> Self {
        Self {
            moves: MoveList::new(),
            scores: StackVec::default(),
            next: 0,
        }
    }

    /// Replaces the moves with those `generate` writes, each scored by `score`.
    pub fn fill(
        &mut self,
        generate: impl FnOnce(&mut MoveList),
        mut score: impl FnMut(Move) -> i32,
    ) {
        generate(&mut self.moves);
        self.scores.clear();
        for &m in self.moves.as_slice() {
            self.scores.push(score(m));
        }
        self.next = 0;
    }

    /// The highest-scoring move not yet handed out.
    pub fn pick_best(&mut self) -> Option<Move> {
        if self.next >= self.moves.len() {
            return None;
        }
        let best = best_index_from(self.scores.as_slice(), self.next);
        self.moves.swap(self.next, best);
        self.scores.as_mut_slice().swap(self.next, best);
        let m = self.moves.get(self.next);
        self.next += 1;
        Some(m)
    }
}

impl Default for ScoredMoves {
    fn default() -> Self {
        Self::new()
    }
}

pub struct MovePicker {
    stage: Stage,
    tt_move: Option<Move>,
    /// The two killers, then the counter-move: quiet moves tried before the rest.
    specials: [Option<Move>; 3],

    scored: ScoredMoves,

    bad_captures: StackVec<Move, MAX_BAD_CAPTURES>,
    bad_idx: usize,
    skip_quiets: bool,
}

impl MovePicker {
    pub fn new(
        tt_move: Option<Move>,
        killer1: Option<Move>,
        killer2: Option<Move>,
        counter_move: Option<Move>,
    ) -> Self {
        Self {
            stage: if tt_move.is_some() {
                Stage::TtMove
            } else {
                Stage::GenCaptures
            },
            tt_move,
            specials: [killer1, killer2, counter_move],
            scored: ScoredMoves::new(),
            bad_captures: StackVec::default(),
            bad_idx: 0,
            skip_quiets: false,
        }
    }

    /// Stops yielding quiet moves (killers and counter-move included); captures continue.
    pub const fn skip_quiets(&mut self) {
        self.skip_quiets = true;
    }

    fn is_fresh_quiet_special(&self, m: Move, board: &Board, earlier: &[Option<Move>]) -> bool {
        Some(m) != self.tt_move
            && !earlier.contains(&Some(m))
            && m.is_quiet()
            && board.is_pseudo_legal(m)
    }

    pub fn next(&mut self, board: &Board, ctx: &OrderingContext) -> Option<Move> {
        loop {
            if self.skip_quiets && self.stage.is_quiet_stage() {
                self.stage = Stage::BadCaptures;
            }
            let found = match self.stage {
                Stage::TtMove => self.tt_move_if_playable(board),
                Stage::GenCaptures => {
                    self.scored.fill(
                        |moves| board.generate_captures(moves),
                        |m| ctx.capture_score(board, m),
                    );
                    self.stage = Stage::GoodCaptures;
                    None
                }
                Stage::GoodCaptures => self.next_good_capture(board),
                Stage::Special(i) => self.special_if_fresh(i, board),
                Stage::GenQuiets => {
                    let threats = QuietThreats::new(board);
                    self.scored.fill(
                        |moves| board.generate_quiets(moves),
                        |m| ctx.quiet_score(board, &threats, m),
                    );
                    self.stage = Stage::Quiets;
                    None
                }
                Stage::Quiets => self.next_untried_quiet(),
                Stage::BadCaptures => self.next_bad_capture(),
                Stage::Done => return None,
            };
            if found.is_some() {
                return found;
            }
        }
    }

    fn tt_move_if_playable(&mut self, board: &Board) -> Option<Move> {
        self.stage = Stage::GenCaptures;
        self.tt_move.filter(|&m| board.is_pseudo_legal(m))
    }

    /// The best capture left that does not lose material; one that does is
    /// kept for the bad-capture stage.
    fn next_good_capture(&mut self, board: &Board) -> Option<Move> {
        while let Some(m) = self.scored.pick_best() {
            if Some(m) == self.tt_move {
                continue;
            }
            if see_ge(board, m, Centipawns::ZERO) {
                return Some(m);
            }
            if self.bad_captures.len() < MAX_BAD_CAPTURES {
                self.bad_captures.push(m);
            }
        }
        self.stage = Stage::Special(0);
        None
    }

    /// The `i`th killer or counter-move, unless it is not a quiet move here
    /// or was already handed out.
    fn special_if_fresh(&mut self, i: usize, board: &Board) -> Option<Move> {
        self.stage = if i + 1 < self.specials.len() {
            Stage::Special(i + 1)
        } else {
            Stage::GenQuiets
        };
        self.specials[i].filter(|&m| self.is_fresh_quiet_special(m, board, &self.specials[..i]))
    }

    /// The best quiet move left that no earlier stage handed out.
    fn next_untried_quiet(&mut self) -> Option<Move> {
        while let Some(m) = self.scored.pick_best() {
            let already_tried = Some(m) == self.tt_move || self.specials.contains(&Some(m));
            if !already_tried {
                return Some(m);
            }
        }
        self.stage = Stage::BadCaptures;
        None
    }

    fn next_bad_capture(&mut self) -> Option<Move> {
        let Some(&m) = self.bad_captures.as_slice().get(self.bad_idx) else {
            self.stage = Stage::Done;
            return None;
        };
        self.bad_idx += 1;
        Some(m)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QStage {
    GenCaptures,
    Captures,
    Done,
}

pub struct QMovePicker {
    stage: QStage,
    scored: ScoredMoves,
}

impl QMovePicker {
    pub fn new() -> Self {
        Self {
            stage: QStage::GenCaptures,
            scored: ScoredMoves::new(),
        }
    }

    pub fn next(&mut self, board: &Board) -> Option<Move> {
        loop {
            match self.stage {
                QStage::GenCaptures => {
                    self.scored.fill(
                        |moves| board.generate_captures(moves),
                        |m| see(board, m).get(),
                    );
                    self.stage = QStage::Captures;
                }

                QStage::Captures => {
                    let picked = self.scored.pick_best();
                    if picked.is_none() {
                        self.stage = QStage::Done;
                    }
                    return picked;
                }

                QStage::Done => return None,
            }
        }
    }
}

impl Default for QMovePicker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::random_game_positions;
    use crate::types::Square;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn sorted(moves: impl IntoIterator<Item = Move>) -> Vec<u16> {
        let mut encoded: Vec<u16> = moves.into_iter().map(u16::from).collect();
        encoded.sort_unstable();
        encoded
    }

    /// One of `own` moves, one of `elsewhere`, or none.
    fn special(rng: &mut StdRng, own: &[Move], elsewhere: &[Move]) -> Option<Move> {
        match rng.gen_range(0..3) {
            0 if !own.is_empty() => Some(own[rng.gen_range(0..own.len())]),
            1 => Some(elsewhere[rng.gen_range(0..elsewhere.len())]),
            _ => None,
        }
    }

    #[test]
    fn every_pseudo_legal_move_is_picked_exactly_once_whatever_the_specials() {
        let positions = random_game_positions(17, 30, 80);
        let elsewhere: Vec<Move> = positions
            .iter()
            .flat_map(|board| {
                let mut moves = MoveList::new();
                board.generate_pseudo_legal_moves(&mut moves);
                moves.as_slice().to_vec()
            })
            .collect();
        let histories = Histories::new();
        let ctx = OrderingContext {
            histories: &histories,
            continuations: [None, None],
        };
        let mut rng = StdRng::seed_from_u64(3);

        for board in &positions {
            let mut generated = MoveList::new();
            board.generate_pseudo_legal_moves(&mut generated);
            let own = generated.as_slice();
            let mut picker = MovePicker::new(
                special(&mut rng, own, &elsewhere),
                special(&mut rng, own, &elsewhere),
                special(&mut rng, own, &elsewhere),
                special(&mut rng, own, &elsewhere),
            );

            let picked = std::iter::from_fn(|| picker.next(board, &ctx));

            assert_eq!(
                sorted(picked),
                sorted(own.iter().copied()),
                "{}",
                board.to_fen()
            );
        }
    }

    #[test]
    fn skipping_quiets_still_picks_every_capture_bad_ones_included() {
        let histories = Histories::new();
        let ctx = OrderingContext {
            histories: &histories,
            continuations: [None, None],
        };
        for board in random_game_positions(19, 30, 80) {
            let mut captures = MoveList::new();
            board.generate_captures(&mut captures);
            let mut picker = MovePicker::new(None, None, None, None);
            picker.skip_quiets();

            let picked = std::iter::from_fn(|| picker.next(&board, &ctx));

            assert_eq!(sorted(picked), sorted(captures.as_slice().iter().copied()));
        }
    }

    fn scored(scores: &[i32]) -> (Vec<Move>, ScoredMoves) {
        let moves: Vec<Move> = (0..scores.len())
            .map(|i| Move::quiet(Square::new(8), Square::new(16 + i as u8)))
            .collect();
        let mut scored = ScoredMoves::new();
        scored.fill(
            |list| moves.iter().for_each(|&m| list.push(m)),
            |m| scores[m.to.index() - 16],
        );
        (moves, scored)
    }

    #[test]
    fn scored_moves_come_out_best_first() {
        let scores = [3, 7, -2, 7, 3, 9, 0];
        let (_, mut moves) = scored(&scores);

        let picked: Vec<i32> = std::iter::from_fn(|| moves.pick_best())
            .map(|m| scores[m.to.index() - 16])
            .collect();

        assert_eq!(picked, [9, 7, 7, 3, 3, 0, -2]);
    }

    #[test]
    fn of_equally_scored_moves_the_first_listed_is_picked() {
        let (moves, mut scored) = scored(&[1, 5, 2, 5]);

        assert_eq!(scored.pick_best(), Some(moves[1]));
    }

    #[test]
    fn quiet_ordering_rescues_a_queen_attacked_by_a_pawn_first() {
        let board = Board::from_fen("4k3/8/8/2p5/3Q4/8/P7/4K3 w - - 0 1").unwrap();
        let histories = Histories::new();
        let ctx = OrderingContext {
            histories: &histories,
            continuations: [None, None],
        };
        let mut picker = MovePicker::new(None, None, None, None);

        let first_quiet = std::iter::from_fn(|| picker.next(&board, &ctx))
            .find(|m| !m.is_capture())
            .unwrap();

        assert_eq!(first_quiet.from, Square::new(27), "{first_quiet:?}");
        assert_eq!(QuietThreats::new(&board).by_pawn & first_quiet.to.bb(), 0);
    }

    #[test]
    fn moving_a_rook_into_a_knight_attack_is_penalized() {
        let board = Board::from_fen("4k3/8/8/3n4/8/R7/8/4K3 w - - 0 1").unwrap();
        let threats = QuietThreats::new(&board);

        let into_attack = threats.adjustment(
            PieceKind::Rook,
            Move::quiet(Square::new(16), Square::new(18)),
        );
        let safe = threats.adjustment(
            PieceKind::Rook,
            Move::quiet(Square::new(16), Square::new(17)),
        );

        assert!(into_attack < safe, "{into_attack} {safe}");
    }
}
