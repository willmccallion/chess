//! Accumulators for every position on the current line, each summing a side's piece and
//! threat inputs, updated lazily from the piece and threat changes each move records. A
//! side's piece features depend on its king's view, so a king move that changes it swaps the
//! piece sum of the old view for that of the new, each kept from the last time that side had
//! the view and brought up to date with the pieces that have moved since. Its threat features
//! depend only on which half of the board its king is on, so crossing between the d and e
//! files rebuilds the accumulator from the new view's piece sum and every threat.

use super::network::{Column, KING_BUCKET_LAYOUT, KING_BUCKETS, Network, PIECE_SQUARE_INPUTS};
use crate::eval::full_threats::active_threat_features;
use crate::eval::full_threats::delta::{self, ThreatDeltas, threat_feature_changes};
use crate::eval::simd::{RowChanges, update_rows, update_rows_from, update_rows_from_both};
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

/// How a side's accumulator follows from the previous position's after a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    /// By the move's piece and threat changes.
    Update,
    /// The king moved to this view on the same half of the board: the threats still follow
    /// by the move's changes, but the piece sum is swapped for this view's.
    SwitchView(KingView),
    /// From every piece and threat.
    Rebuild,
}

/// How `perspective`'s accumulator follows after a move that made `changes` and recorded
/// `threats`.
fn link(perspective: Color, changes: &[PieceChange], threats: &ThreatDeltas) -> Link {
    if threats.overflowed {
        return Link::Rebuild;
    }
    match king_views(perspective, changes) {
        Some((before, after)) if before.is_mirrored() != after.is_mirrored() => Link::Rebuild,
        Some((before, after)) if before != after => Link::SwitchView(after),
        _ => Link::Update,
    }
}

/// How to bring a side's accumulator up to the current position.
enum Route {
    /// Apply every move since ply `base`.
    Update {
        base: usize,
    },
    /// Apply every move since ply `base`, swapping views at ply `switch`.
    SwitchView {
        base: usize,
        switch: usize,
        view: KingView,
    },
    Rebuild,
}

/// Undoes `changes` on each piece's squares.
fn undo_changes(pieces: &mut [Bitboard; 13], changes: &[PieceChange]) {
    for change in changes {
        let square = 1 << change.sq;
        match change.action {
            Change::Add => pieces[change.piece.index()] &= !square,
            Change::Remove => pieces[change.piece.index()] |= square,
        }
    }
}

/// Every view a side can have: each king bucket, mirrored or not.
const VIEWS: usize = 2 * KING_BUCKETS;

/// Accumulators of one position, indexed by perspective.
type Pair = [Column; 2];

/// A FEN can hold more pieces than a game, but never more than one per square.
const MAX_PIECES: usize = 64;

/// The piece sum one side last rebuilt with one view, and the pieces it summed.
#[derive(Clone)]
struct Rebuilt {
    piece_sums: Column,
    /// Each piece's squares, indexed by `Piece::index`.
    pieces: [Bitboard; 13],
}

impl Rebuilt {
    const fn empty(net: &Network) -> Self {
        Self {
            piece_sums: net.feature_bias,
            pieces: [0; 13],
        }
    }

    /// Brings the piece sum, seen by `perspective` with `view`, up to `pieces`.
    fn bring_to(
        &mut self,
        net: &Network,
        pieces: &[Bitboard; 13],
        perspective: Color,
        view: KingView,
    ) {
        let features = self.changes_to(pieces, perspective, view);
        update_rows(
            &mut self.piece_sums.0,
            net.feature_weights(),
            features.adds.as_slice(),
            features.subs.as_slice(),
        );
        self.pieces = *pieces;
    }

    /// Features to add and remove, as seen with `view`, to turn these pieces into `pieces`.
    fn changes_to(
        &self,
        pieces: &[Bitboard; 13],
        perspective: Color,
        view: KingView,
    ) -> FeatureChanges<MAX_PIECES> {
        let mut features = FeatureChanges::default();
        for piece in Piece::ALL {
            let now = pieces[piece.index()];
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
    /// The view each accumulator was computed with.
    views: [KingView; 2],
    /// Indexed by perspective.
    computed: [bool; 2],
    /// How each side's accumulator follows from the previous position's.
    links: [Link; 2],
}

impl Ply {
    fn new() -> Self {
        Self {
            changes: StackVec::default(),
            threat_changes: ThreatDeltas::default(),
            accumulators: [Column::ZERO; 2],
            views: [KingView::new(Color::White, 0); 2],
            computed: [false; 2],
            links: [Link::Update; 2],
        }
    }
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
        self.plies[0].computed = [false; 2];
    }

    /// Records `m`, about to be made in `before`.
    pub fn push_move(&mut self, before: PositionView, m: Move) {
        self.top += 1;
        if self.plies.len() == self.top {
            self.plies.push(Ply::new());
        }
        let ply = &mut self.plies[self.top];
        ply.computed = [false; 2];
        ply.changes.clear();
        record_piece_changes(before, m, &mut ply.changes);
        delta::record_move(before, m, &mut ply.threat_changes);
        let (changes, threats) = (ply.changes.as_slice(), &ply.threat_changes);
        ply.links = [Color::White, Color::Black].map(|side| link(side, changes, threats));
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

    /// Accumulators of the current position, which is `position`, indexed by perspective.
    pub fn current(&mut self, net: &Network, position: PositionView) -> &Pair {
        for perspective in [Color::White, Color::Black] {
            match self.route(perspective) {
                Route::Update { base } => {
                    self.update_from(net, base, self.top, position, perspective);
                }
                Route::SwitchView { base, switch, view } => {
                    self.update_from(net, base, switch - 1, position, perspective);
                    self.switch_view(net, switch, view, position, perspective);
                    self.update_from(net, switch, self.top, position, perspective);
                }
                Route::Rebuild => self.rebuild_top(net, position, perspective),
            }
        }
        &self.plies[self.top].accumulators
    }

    /// How to bring `perspective`'s accumulator up to date: from the latest ply where it is
    /// computed, if the moves since change its view at most once and on the same half.
    fn route(&self, perspective: Color) -> Route {
        let side = perspective as usize;
        let mut switch = None;
        for index in (0..=self.top).rev() {
            let ply = &self.plies[index];
            if ply.computed[side] {
                return match switch {
                    None => Route::Update { base: index },
                    Some((switch, view)) => Route::SwitchView {
                        base: index,
                        switch,
                        view,
                    },
                };
            }
            match ply.links[side] {
                Link::Update => {}
                Link::SwitchView(view) if switch.is_none() => switch = Some((index, view)),
                Link::SwitchView(_) | Link::Rebuild => return Route::Rebuild,
            }
        }
        Route::Rebuild
    }

    /// Applies each move's piece and threat changes after ply `base` up to ply `end`. The
    /// king stayed on its half of the board, so the current position's king orients every
    /// threat change.
    fn update_from(
        &mut self,
        net: &Network,
        base: usize,
        end: usize,
        position: PositionView,
        perspective: Color,
    ) {
        let side = perspective as usize;
        let king_square = position.king_square(perspective);
        let mut threats = FeatureChanges::default();
        for index in base + 1..=end {
            let (before, after) = self.plies.split_at_mut(index);
            let (parent, ply) = (&before[index - 1], &mut after[0]);
            let view = parent.views[side];
            let mut pieces = FeatureChanges::<MAX_PIECE_CHANGES>::default();
            for change in ply.changes.as_slice() {
                if let Some(feature) = piece_feature(perspective, view, change.piece, change.sq) {
                    pieces.push(feature, change.action);
                }
            }
            threat_feature_changes(&ply.threat_changes, perspective, king_square, &mut threats);
            update_rows_from_both(
                &parent.accumulators[side].0,
                &mut ply.accumulators[side].0,
                &RowChanges {
                    rows: net.feature_weights(),
                    adds: pieces.adds.as_slice(),
                    subs: pieces.subs.as_slice(),
                },
                &RowChanges {
                    rows: net.threat_weights(),
                    adds: threats.adds.as_slice(),
                    subs: threats.subs.as_slice(),
                },
            );
            ply.views[side] = view;
            ply.computed[side] = true;
        }
    }

    /// Computes ply `switch`, whose move took the king to `view` on the same half of the
    /// board, from the ply before: that ply's piece sum swapped for `view`'s, and the move's
    /// threat changes.
    fn switch_view(
        &mut self,
        net: &Network,
        switch: usize,
        view: KingView,
        position: PositionView,
        perspective: Color,
    ) {
        let side = perspective as usize;
        let after = self.pieces_at(switch, position);
        let mut before = after;
        undo_changes(&mut before, self.plies[switch].changes.as_slice());
        let mut threats = FeatureChanges::default();
        let king_square = position.king_square(perspective);
        let (earlier, later) = self.plies.split_at_mut(switch);
        let (parent, ply) = (&earlier[switch - 1], &mut later[0]);
        threat_feature_changes(&ply.threat_changes, perspective, king_square, &mut threats);

        let old = rebuilt_with(&mut self.rebuilt, net, perspective, parent.views[side]);
        old.bring_to(net, &before, perspective, parent.views[side]);
        update_rows_from_both(
            &parent.accumulators[side].0,
            &mut ply.accumulators[side].0,
            &RowChanges {
                rows: old.piece_sums.0.as_slice(),
                adds: &[],
                subs: &[0],
            },
            &RowChanges {
                rows: net.threat_weights(),
                adds: threats.adds.as_slice(),
                subs: threats.subs.as_slice(),
            },
        );
        let new = rebuilt_with(&mut self.rebuilt, net, perspective, view);
        new.bring_to(net, &after, perspective, view);
        update_rows(
            &mut ply.accumulators[side].0,
            new.piece_sums.0.as_slice(),
            &[0],
            &[],
        );
        ply.views[side] = view;
        ply.computed[side] = true;
    }

    /// Each piece's squares at ply `index`, from the current position's, which is
    /// `position`, by undoing every move since, latest first.
    fn pieces_at(&self, index: usize, position: PositionView) -> [Bitboard; 13] {
        let mut pieces = *position.piece_bb;
        for ply in self.plies[index + 1..=self.top].iter().rev() {
            undo_changes(&mut pieces, ply.changes.as_slice());
        }
        pieces
    }

    /// Brings the piece sum last rebuilt with the current view up to `position`, then adds
    /// every threat to it.
    fn rebuild_top(&mut self, net: &Network, position: PositionView, perspective: Color) {
        let side = perspective as usize;
        let view = KingView::of(position, perspective);
        let rebuilt = rebuilt_with(&mut self.rebuilt, net, perspective, view);
        rebuilt.bring_to(net, position.piece_bb, perspective, view);
        self.threat_features.clear();
        active_threat_features(position, perspective, &mut self.threat_features);
        let ply = &mut self.plies[self.top];
        update_rows_from(
            &rebuilt.piece_sums.0,
            &mut ply.accumulators[side].0,
            net.threat_weights(),
            &self.threat_features,
            &[],
        );
        ply.views[side] = view;
        ply.computed[side] = true;
    }
}

/// `perspective`'s piece sum last rebuilt with `view`, among every side's and view's.
fn rebuilt_with<'a>(
    rebuilt: &'a mut [Option<Rebuilt>],
    net: &Network,
    perspective: Color,
    view: KingView,
) -> &'a mut Rebuilt {
    rebuilt[perspective as usize * VIEWS + view.index()].get_or_insert_with(|| Rebuilt::empty(net))
}
