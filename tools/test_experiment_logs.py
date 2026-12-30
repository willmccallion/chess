"""Run with `python3 -m unittest discover tools`."""
import math
import unittest

from experiment_logs import elo_with_error, format_elo, parse_match, parse_training, training_settings

TRAINING_HEADER = """\
     Running `target/release/chess-trainer june.binpack --net-id net-a --threads 10 --lr 0.001 --wdl 0.0 --wdl-end 0.3`
\x1b[34;1mTraining Preamble\x1b[0m
Net Name               : \x1b[32;1mnet-a\x1b[0m
Positions / Superbatch : \x1b[31m1000\x1b[0m
End Superbatch         : \x1b[31m4\x1b[0m
"""
SECOND_SUPERBATCH_HALF_DONE = """\
superbatch \x1b[36m1\x1b[0m | time \x1b[36m9.0\x1b[0ms | running loss \x1b[36m0.0125\x1b[0m | \x1b[36m100\x1b[0m pos/sec | total time \x1b[36m9.0\x1b[0ms
superbatch \x1b[36m2\x1b[0m [\x1b[35m50.0\x1b[0m% (\x1b[36m5\x1b[0m/\x1b[36m10\x1b[0m batches, \x1b[36m200\x1b[0m pos/sec)]
"""
FIRST_SUPERBATCH_STARTED = "superbatch 1 [0.0% (1/10 batches, 200 pos/sec)]\n"

MATCH_HEADER = """\
Tournament: new vs old
Time control: 10000ms + 100ms/move
Rounds: 400, Concurrency: 22
SPRT: elo0=-5 elo1=0 alpha=0.05 beta=0.05 bounds=[-2.94, 2.94]
---
"""
THREE_GAMES = """\
Game   1/400: new vs old -> 1-0 (checkmate, 79 plies)  [new 1.0 - 0.0 old] [+inf]
Game   2/400: old vs new -> 1-0 (adjudication, 80 plies)  [new 1.0 - 1.0 old] [0]
  SPRT: LLR 0.10 [-2.94, 2.94] after 1 pairs
Game   3/400: old vs new -> 1/2-1/2 (repetition, 81 plies)  [new 1.5 - 1.5 old] [0]
"""
SUMMARY = """\
  Score: 1.5 - 1.5  [+3 +/- 7 Elo]
  SPRT:  H1 accepted (engine1 is stronger)
"""


class ParseTraining(unittest.TestCase):
    def test_a_running_log_shows_progress_loss_and_time_left(self):
        training = parse_training(TRAINING_HEADER + SECOND_SUPERBATCH_HALF_DONE)

        self.assertEqual((training.net_id, training.superbatch, training.end_superbatch), ("net-a", 2, 4))
        self.assertEqual(training.fraction_done, 1.5 / 4)
        self.assertEqual(training.losses, (0.0125,))
        self.assertEqual(training.seconds_left, 2500 / 200)
        self.assertFalse(training.is_finished)

    def test_the_first_superbatch_has_no_loss_yet(self):
        self.assertEqual(parse_training(TRAINING_HEADER + FIRST_SUPERBATCH_STARTED).losses, ())

    def test_a_log_that_has_not_reached_training_is_not_a_run(self):
        self.assertIsNone(parse_training("building '/nix/store/x.drv'...\n"))
        self.assertIsNone(parse_training(TRAINING_HEADER))

    def test_settings_leave_out_flags_that_do_not_change_the_recipe(self):
        self.assertEqual(training_settings(TRAINING_HEADER), "--lr 0.001 --wdl 0.0 --wdl-end 0.3")
        self.assertEqual(training_settings(""), "")


class ParseMatch(unittest.TestCase):
    def test_a_running_match_counts_results_from_the_first_nets_side(self):
        match = parse_match(MATCH_HEADER + THREE_GAMES)

        self.assertEqual((match.net, match.rival), ("new", "old"))
        self.assertEqual((match.games, match.rounds), (3, 400))
        self.assertAlmostEqual(match.elo, 0)
        self.assertEqual((match.sprt_bounds, match.llr), ("-5,0", "0.10 [-2.94, 2.94]"))
        self.assertFalse(match.is_finished)

    def test_a_finished_match_takes_the_runners_estimate_and_verdict(self):
        match = parse_match(MATCH_HEADER + THREE_GAMES + SUMMARY)

        self.assertEqual((match.elo, match.elo_error, match.verdict), (3, 7, "H1 accepted"))
        self.assertTrue(match.is_finished)

    def test_the_pace_is_the_clock_or_the_nodes_per_move(self):
        by_nodes = MATCH_HEADER.replace("Time control: 10000ms + 100ms/move", "Nodes per move: 10000")
        odds = MATCH_HEADER.replace("10000ms + 100ms/move", "new 10000ms + 100ms/move, old 5000ms + 50ms/move")

        paces = [parse_match(header).pace for header in (MATCH_HEADER, by_nodes, odds)]

        self.assertEqual(paces, ["10+0.1", "10k nodes", "time odds"])

    def test_a_match_without_games_has_an_unknown_elo(self):
        match = parse_match(MATCH_HEADER)

        self.assertEqual((match.games, match.elo, match.elo_error), (0, 0, math.inf))

    def test_other_logs_are_not_matches(self):
        self.assertIsNone(parse_match(TRAINING_HEADER))


class EloWithError(unittest.TestCase):
    def test_it_agrees_with_the_runner_on_a_real_match(self):
        elo, error = elo_with_error(wins=914, draws=2090, losses=996)

        self.assertEqual(round(elo), -7)
        self.assertAlmostEqual(error, 7, delta=1)

    def test_a_clean_sweep_is_infinite(self):
        self.assertEqual(elo_with_error(3, 0, 0)[0], math.inf)
        self.assertEqual(elo_with_error(0, 0, 3)[0], -math.inf)


class FormatElo(unittest.TestCase):
    def test_an_estimate_that_rounds_to_zero_has_no_sign(self):
        self.assertEqual([format_elo(-0.4, 28), format_elo(0.4, 28)], ["0 ±28", "0 ±28"])

    def test_other_estimates_keep_their_sign(self):
        self.assertEqual(
            [format_elo(9.2, 5), format_elo(-7.1, 6), format_elo(math.inf, math.inf)],
            ["+9 ±5", "-7 ±6", "+inf"],
        )


if __name__ == "__main__":
    unittest.main()
