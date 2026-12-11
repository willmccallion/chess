//! Accumulators for every position on the current line, updated lazily from the piece and
//! threat changes each move records. A side's piece features depend on where its king is,
//! so a king move that changes that side's view rebuilds its piece accumulator instead, from
//! the last one that side had with the new view and the pieces that have moved since. Its
//! threat features depend only on which half of the board its king is on, so crossing
//! between the d and e files rebuilds its threat accumulator from every threat.

use super::network::{Column, KING_BUCKET_LAYOUT, KING_BUCKETS, Network, PIECE_SQUARE_INPUTS};
use crate::eval::full_threats::active_threat_features;
use crate::eval::full_threats::delta::{self, ThreatDeltas, threat_feature_changes};
use crate::eval::simd::{update_rows, update_rows_from};
use crate::eval::{
    Change, FeatureChanges, MAX_PIECE_CHANGES, PieceChange, PositionView, record_piece_changes,
};
use crate::types::{Bitboard, Color, Move, Piece, PieceKind, StackVec};

/// How one side indexes its features: by its king's bucket, on a board mirrored left to
/// right whenever that king is on files e–h, as bullet's `ChessBucketsMirrored` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KingView {
    bucket_offset: usize,
    file_flip: usize,
}

impl KingView {
    const MIRROR: usize = 0b111;

    pub(super) const fn new(perspective: Color, king_square: usize) -> Self {
        let square = relative_square(perspective, king_square);
        let file = square % 8;
        let is_mirrored = file > 3;
        let folded_file = if is_mirrored { 7 - file } else { file };
        Self {
            bucket_offset: PIECE_SQUARE_INPUTS * KING_BUCKET_LAYOUT[square / 8 * 4 + folded_file],
            file_flip: if is_mirrored { Self::MIRROR } else { 0 },
        }
    }

    pub(super) const fn of(position: PositionView, perspective: Color) -> Self {
        Self::new(perspective, position.king_square(perspective))
    }

    /// `owner`'s `kind` on `square` within one block of piece-square inputs: the
    /// perspective's own pieces first, ranks flipped for Black and files for a mirrored view.
    pub(super) const fn mirrored_feature(
        self,
        perspective: Color,
        owner: Color,
        kind: PieceKind,
        square: usize,
    ) -> usize {
        let side = if owner as usize == perspective as usize {
            0
        } else {
            384
        };
        side + 64 * kind as usize + (relative_square(perspective, square) ^ self.file_flip)
    }

    /// This view's slot among the `VIEWS` a side can have.
    const fn index(self) -> usize {
        2 * (self.bucket_offset / PIECE_SQUARE_INPUTS) + self.file_flip % 2
    }

    const fn is_mirrored(self) -> bool {
        self.file_flip != 0
    }
}

/// `square` seen from `perspective`: ranks flipped for Black.
const fn relative_square(perspective: Color, square: usize) -> usize {
    match perspective {
        Color::White => square,
        Color::Black => square ^ 0b11_1000,
    }
}

/// Bullet's index of `owner`'s `kind` on `square`, seen from `perspective` with `view`: the
/// king's bucket, then the perspective's own pieces before the other side's.
pub(super) const fn feature_index(
    perspective: Color,
    view: KingView,
    owner: Color,
    kind: PieceKind,
    square: usize,
) -> usize {
    view.bucket_offset + view.mirrored_feature(perspective, owner, kind, square)
}

fn piece_feature(perspective: Color, view: KingView, piece: Piece, square: usize) -> Option<usize> {
    Some(feature_index(
        perspective,
        view,
        piece.color()?,
        piece.kind()?,
        square,
    ))
}

/// Features active in `position` from `perspective`.
pub fn active_features(position: PositionView, perspective: Color) -> impl Iterator<Item = usize> {
    let view = KingView::of(position, perspective);
    (0..64).filter_map(move |square| {
        piece_feature(perspective, view, position.piece_on[square], square)
    })
}

/// The views of `perspective` before and after `changes`, if they move its king.
fn king_views(perspective: Color, changes: &[PieceChange]) -> Option<(KingView, KingView)> {
    let king = Piece::from_kind(PieceKind::King, perspective);
    let king_square = |action| {
        changes
            .iter()
            .find(|change| change.piece == king && change.action == action)
            .map(|change| change.sq)
    };
    let from = king_square(Change::Remove)?;
    let to = king_square(Change::Add)?;
    Some((
        KingView::new(perspective, from),
        KingView::new(perspective, to),
    ))
}

/// The two sums each side keeps, updated and rebuilt by their own rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Pieces,
    Threats,
}

const PARTS: usize = 2;

/// Whether `perspective`'s sum of `part` cannot follow from the previous position's after
/// a move that made `changes` and recorded `threats`.
fn needs_rebuild(
    part: Part,
    perspective: Color,
    changes: &[PieceChange],
    threats: &ThreatDeltas,
) -> bool {
    let views = king_views(perspective, changes);
    match part {
        Part::Pieces => views.is_some_and(|(before, after)| before != after),
        Part::Threats => {
            threats.overflowed
                || views.is_some_and(|(before, after)| before.is_mirrored() != after.is_mirrored())
        }
    }
}

/// Every view a side can have: each king bucket, mirrored or not.
const VIEWS: usize = 2 * KING_BUCKETS;

/// Accumulators of one position, indexed by perspective.
type Pair = [Column; 2];

/// A FEN can hold more pieces than a game, but never more than one per square.
const MAX_PIECES: usize = 64;

/// `out = base` plus the added features' weights minus the removed ones', in one pass.
fn accumulate<const N: usize>(
    net: &Network,
    base: &Column,
    features: &FeatureChanges<N>,
    out: &mut Column,
) {
    update_rows_from(
        &base.0,
        &mut out.0,
        net.feature_weights(),
        features.adds.as_slice(),
        features.subs.as_slice(),
    );
}

/// The accumulator one side last rebuilt with one view, and the pieces it summed.
#[derive(Clone)]
struct Rebuilt {
    accumulator: Column,
    /// Each piece's squares, indexed by `Piece::index`.
    pieces: [Bitboard; 13],
}

impl Rebuilt {
    const fn empty(net: &Network) -> Self {
        Self {
            accumulator: net.feature_bias,
            pieces: [0; 13],
        }
    }

    /// Features to add and remove, as seen with `view`, to turn these pieces into `position`'s.
    fn changes_to(
        &self,
        position: PositionView,
        perspective: Color,
        view: KingView,
    ) -> FeatureChanges<MAX_PIECES> {
        let mut features = FeatureChanges::default();
        for piece in Piece::ALL {
            let now = position.piece_bb[piece.index()];
            let before = self.pieces[piece.index()];
            for (squares, change) in [
                (now & !before, Change::Add),
                (before & !now, Change::Remove),
            ] {
                push_features(&mut features, perspective, view, piece, squares, change);
            }
        }
        features
    }
}

fn push_features(
    features: &mut FeatureChanges<MAX_PIECES>,
    perspective: Color,
    view: KingView,
    piece: Piece,
    mut squares: Bitboard,
    change: Change,
) {
    while squares != 0 {
        let square = squares.trailing_zeros() as usize;
        squares &= squares - 1;
        if let Some(feature) = piece_feature(perspective, view, piece, square) {
            features.push(feature, change);
        }
    }
}

#[derive(Clone)]
struct Ply {
    /// What the move into this position changed.
    changes: StackVec<PieceChange, MAX_PIECE_CHANGES>,
    /// Which attacker-target pairs the move into this position made and broke.
    threat_changes: ThreatDeltas,
    accumulators: Pair,
    threat_accumulators: Pair,
    /// The view each piece accumulator was computed with.
    views: [KingView; 2],
    /// Indexed by part, then perspective.
    computed: [[bool; 2]; PARTS],
    /// Whether a side's sum of a part cannot be updated from the previous position's,
    /// indexed like `computed`.
    rebuilds: [[bool; 2]; PARTS],
}

impl Ply {
    fn new() -> Self {
        Self {
            changes: StackVec::default(),
            threat_changes: ThreatDeltas::default(),
            accumulators: [Column::ZERO; 2],
            threat_accumulators: [Column::ZERO; 2],
            views: [KingView::new(Color::White, 0); 2],
            computed: [[false; 2]; PARTS],
            rebuilds: [[false; 2]; PARTS],
        }
    }
}

/// A position's piece and threat sums, each indexed by perspective.
pub struct Accumulators<'a> {
    pub pieces: &'a Pair,
    pub threats: &'a Pair,
}

pub struct AccumulatorStack {
    plies: Vec<Ply>,
    top: usize,
    /// The last rebuild with each view, indexed by perspective then `KingView::index`.
    rebuilt: Vec<Option<Rebuilt>>,
    /// Room for a position's threat features while a threat accumulator is rebuilt.
    threat_features: Vec<usize>,
}

/// A copy rooted at the current position, without the line that led to it: a search never
/// steps back past its root, and a stack that does refreshes as a mid-line board would.
impl Clone for AccumulatorStack {
    fn clone(&self) -> Self {
        Self {
            plies: vec![self.plies[self.top].clone()],
            top: 0,
            rebuilt: self.rebuilt.clone(),
            threat_features: Vec::new(),
        }
    }
}

impl Default for AccumulatorStack {
    fn default() -> Self {
        Self::new()
    }
}

impl AccumulatorStack {
    pub fn new() -> Self {
        Self {
            plies: vec![Ply::new()],
            top: 0,
            rebuilt: std::iter::repeat_with(|| None).take(2 * VIEWS).collect(),
            threat_features: Vec::new(),
        }
    }

    /// Forgets the line: the current position becomes an uncomputed root.
    pub fn reset(&mut self) {
        self.top = 0;
        self.plies[0].computed = [[false; 2]; PARTS];
    }

    /// Records `m`, about to be made in `before`.
    pub fn push_move(&mut self, before: PositionView, m: Move) {
        self.top += 1;
        if self.plies.len() == self.top {
            self.plies.push(Ply::new());
        }
        let ply = &mut self.plies[self.top];
        ply.computed = [[false; 2]; PARTS];
        ply.changes.clear();
        record_piece_changes(before, m, &mut ply.changes);
        delta::record_move(before, m, &mut ply.threat_changes);
        let (changes, threats) = (ply.changes.as_slice(), &ply.threat_changes);
        ply.rebuilds = [Part::Pieces, Part::Threats].map(|part| {
            [Color::White, Color::Black].map(|side| needs_rebuild(part, side, changes, threats))
        });
    }

    /// Steps back a move. Past the first ply the stack recorded, as on a
    /// board whose state was made mid-line, the position is one it never
    /// held, so it is forgotten and refreshed when next evaluated.
    pub fn pop_move(&mut self) {
        if self.top == 0 {
            self.reset();
        } else {
            self.top -= 1;
        }
    }

    /// Accumulators of the current position, which is `position`.
    pub fn current(&mut self, net: &Network, position: PositionView) -> Accumulators<'_> {
        for perspective in [Color::White, Color::Black] {
            match self.update_base(Part::Pieces, perspective) {
                Some(base) => self.update_from(net, base, perspective),
                None => self.rebuild_top(net, position, perspective),
            }
            match self.update_base(Part::Threats, perspective) {
                Some(base) => self.update_threats_from(net, base, position, perspective),
                None => self.rebuild_threats(net, position, perspective),
            }
        }
        let ply = &self.plies[self.top];
        Accumulators {
            pieces: &ply.accumulators,
            threats: &ply.threat_accumulators,
        }
    }

    /// The latest ply whose `perspective` sum of `part` is computed, if every move since
    /// can be applied to it as an update.
    fn update_base(&self, part: Part, perspective: Color) -> Option<usize> {
        let (part, side) = (part as usize, perspective as usize);
        for index in (0..=self.top).rev() {
            let ply = &self.plies[index];
            if ply.computed[part][side] {
                return Some(index);
            }
            if ply.rebuilds[part][side] {
                return None;
            }
        }
        None
    }

    fn update_from(&mut self, net: &Network, base: usize, perspective: Color) {
        let side = perspective as usize;
        for index in base + 1..=self.top {
            let (before, after) = self.plies.split_at_mut(index);
            let parent = &before[index - 1];
            let ply = &mut after[0];
            let view = parent.views[side];
            let mut features = FeatureChanges::<MAX_PIECE_CHANGES>::default();
            for change in ply.changes.as_slice() {
                if let Some(feature) = piece_feature(perspective, view, change.piece, change.sq) {
                    features.push(feature, change.action);
                }
            }
            accumulate(
                net,
                &parent.accumulators[side],
                &features,
                &mut ply.accumulators[side],
            );
            ply.views[side] = view;
            ply.computed[Part::Pieces as usize][side] = true;
        }
    }

    /// Applies each move's threat changes since `base`. The king stayed on its half of the
    /// board, so the current position's king orients every one of them.
    fn update_threats_from(
        &mut self,
        net: &Network,
        base: usize,
        position: PositionView,
        perspective: Color,
    ) {
        let side = perspective as usize;
        let king_square = position.king_square(perspective);
        let mut features = FeatureChanges::default();
        for index in base + 1..=self.top {
            let (before, after) = self.plies.split_at_mut(index);
            let (parent, ply) = (&before[index - 1], &mut after[0]);
            threat_feature_changes(&ply.threat_changes, perspective, king_square, &mut features);
            update_rows_from(
                &parent.threat_accumulators[side].0,
                &mut ply.threat_accumulators[side].0,
                net.threat_weights(),
                features.adds.as_slice(),
                features.subs.as_slice(),
            );
            ply.computed[Part::Threats as usize][side] = true;
        }
    }

    fn rebuild_threats(&mut self, net: &Network, position: PositionView, perspective: Color) {
        let side = perspective as usize;
        self.threat_features.clear();
        active_threat_features(position, perspective, &mut self.threat_features);
        let ply = &mut self.plies[self.top];
        let sums = &mut ply.threat_accumulators[side];
        *sums = Column::ZERO;
        update_rows(
            &mut sums.0,
            net.threat_weights(),
            &self.threat_features,
            &[],
        );
        ply.computed[Part::Threats as usize][side] = true;
    }

    fn rebuild_top(&mut self, net: &Network, position: PositionView, perspective: Color) {
        let side = perspective as usize;
        let view = KingView::of(position, perspective);
        let rebuilt =
            self.rebuilt[side * VIEWS + view.index()].get_or_insert_with(|| Rebuilt::empty(net));
        let features = rebuilt.changes_to(position, perspective, view);
        let ply = &mut self.plies[self.top];
        accumulate(
            net,
            &rebuilt.accumulator,
            &features,
            &mut ply.accumulators[side],
        );
        rebuilt.accumulator = ply.accumulators[side];
        rebuilt.pieces = *position.piece_bb;
        ply.views[side] = view;
        ply.computed[Part::Pieces as usize][side] = true;
    }
}
