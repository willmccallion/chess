//! Calling games whose outcome is no longer in doubt from the engines' own scores.

use crate::game_runner::{GameResult, win_for};
use crate::search::Score;
use crate::types::{Centipawns, Color};

/// When a game is called from its scores.
///
/// A side ahead by `win_score` or mating in each score of `win_plies` plies in a row
/// wins; every score of `draw_plies` plies in a row within `draw_score` of level, from
/// ply `draw_min_ply` on, draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdjudicationRules {
    pub win_score: Centipawns,
    pub win_plies: usize,
    pub draw_score: Centipawns,
    pub draw_plies: usize,
    pub draw_min_ply: usize,
}

/// Follows a game's scores, ply by ply, and calls it once the rules allow.
pub struct Adjudicator {
    rules: AdjudicationRules,
    winning_streak: usize,
    winning_side: Option<Color>,
    quiet_streak: usize,
}

impl Adjudicator {
    #[must_use]
    pub const fn new(rules: AdjudicationRules) -> Self {
        Self {
            rules,
            winning_streak: 0,
            winning_side: None,
            quiet_streak: 0,
        }
    }

    /// Records the score the side to move, `side_to_move`, found at `ply`; returns the
    /// result once the game can be called.
    pub fn observe(&mut self, score: Score, side_to_move: Color, ply: usize) -> Option<GameResult> {
        let score = score.for_white(side_to_move);
        let leader = self.leader(score);
        if leader.is_some() && leader == self.winning_side {
            self.winning_streak += 1;
        } else {
            self.winning_streak = usize::from(leader.is_some());
        }
        self.winning_side = leader;
        if let Some(winner) = leader
            && self.winning_streak >= self.rules.win_plies
        {
            return Some(win_for(winner));
        }

        let is_level = matches!(score, Score::Centipawns(cp) if cp.abs() <= self.rules.draw_score);
        self.quiet_streak = if is_level && ply >= self.rules.draw_min_ply {
            self.quiet_streak + 1
        } else {
            0
        };
        (self.quiet_streak >= self.rules.draw_plies).then_some(GameResult::Draw)
    }

    /// The side `score`, from White's point of view, has clearly won for, if any.
    fn leader(&self, score: Score) -> Option<Color> {
        let white_leads = match score {
            Score::MateIn(moves) => moves > 0,
            Score::Centipawns(cp) if cp.abs() >= self.rules.win_score => cp > Centipawns::ZERO,
            Score::Centipawns(_) => return None,
        };
        Some(if white_leads {
            Color::White
        } else {
            Color::Black
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RULES: AdjudicationRules = AdjudicationRules {
        win_score: Centipawns::new(1000),
        win_plies: 4,
        draw_score: Centipawns::new(10),
        draw_plies: 8,
        draw_min_ply: 60,
    };

    fn cp(value: i32) -> Score {
        Score::Centipawns(Centipawns::new(value))
    }

    /// Feeds `scores`, each White's, one ply apart from `first_ply`, and returns every call.
    fn observe_all(scores: &[Score], first_ply: usize) -> Vec<Option<GameResult>> {
        let mut adjudicator = Adjudicator::new(RULES);
        scores
            .iter()
            .enumerate()
            .map(|(i, &score)| adjudicator.observe(score, Color::White, first_ply + i))
            .collect()
    }

    #[test]
    fn a_lasting_big_advantage_wins_on_its_last_ply_and_not_before() {
        let calls = observe_all(&[cp(-2500); 4], 0);

        assert_eq!(calls, [None, None, None, Some(GameResult::BlackWin)]);
    }

    #[test]
    fn a_big_advantage_that_fades_is_not_called() {
        let calls = observe_all(&[cp(1500), cp(1500), cp(1500), cp(50), cp(1500)], 0);

        assert!(calls.iter().all(Option::is_none));
    }

    #[test]
    fn a_big_advantage_that_changes_hands_starts_its_count_again() {
        let calls = observe_all(&[cp(1500), cp(1500), cp(1500), cp(-1500)], 0);

        assert!(calls.iter().all(Option::is_none));
    }

    #[test]
    fn mate_scores_count_for_the_mating_side() {
        let calls = observe_all(&[Score::MateIn(5), cp(1200), Score::MateIn(3), cp(4000)], 0);

        assert_eq!(calls.last(), Some(&Some(GameResult::WhiteWin)));
    }

    #[test]
    fn scores_are_read_for_the_side_to_move() {
        let mut adjudicator = Adjudicator::new(RULES);

        let calls: Vec<_> = (0..4)
            .map(|ply| adjudicator.observe(Score::MateIn(2), Color::Black, ply))
            .collect();

        assert_eq!(calls.last(), Some(&Some(GameResult::BlackWin)));
    }

    #[test]
    fn level_scores_draw_only_from_the_minimum_ply() {
        let early = observe_all(&[cp(3); 8], 0);
        let late = observe_all(&[cp(3); 8], 60);

        assert_eq!(early.last(), Some(&None));
        assert_eq!(late[..7], [None; 7]);
        assert_eq!(late.last(), Some(&Some(GameResult::Draw)));
    }

    #[test]
    fn one_score_off_level_starts_the_draw_count_again() {
        let mut scores = [cp(0); 8];
        scores[4] = cp(11);

        let calls = observe_all(&scores, 60);

        assert!(calls.iter().all(Option::is_none));
    }
}
