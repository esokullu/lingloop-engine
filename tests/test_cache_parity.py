import copy
import unittest

from cache_parity import PROMPTS, compare


class ParityTest(unittest.TestCase):
    def setUp(self):
        self.ref = {"version": 1, "steps": 2, "rows": []}
        for prompt in PROMPTS:
            trace = [
                {"id": 1, "logprob": -0.01, "top": [[1, -0.01], [2, -3], [3, -4.01], [4, -4.02]]}
                for _ in range(2)
            ]
            self.ref["rows"].append({"prompt": prompt, "trace": trace})
        self.test = copy.deepcopy(self.ref)
        self.last = self.test["rows"][-1]["trace"][-1]

    def test_tolerates_small_numeric_and_rank_differences(self):
        self.last["top"][2:] = [[4, -4.00], [3, -4.03]]
        self.assertAlmostEqual(compare(self.ref, self.test, 0.1), 0.02)

    def test_rejects_changed_greedy_token_late_in_run(self):
        self.last["id"] = 2
        with self.assertRaisesRegex(ValueError, "Greedy token changed"):
            compare(self.ref, self.test, 0.1)

    def test_rejects_shift_in_unselected_candidate(self):
        self.last["top"][1][1] = -2.5
        with self.assertRaisesRegex(ValueError, "Token 2 logprob changed"):
            compare(self.ref, self.test, 0.1)

    def test_rejects_lost_candidate_and_incomplete_run(self):
        self.last["top"][1][0] = 8
        with self.assertRaisesRegex(ValueError, "Top candidates disagree"):
            compare(self.ref, self.test, 0.1)
        self.test["rows"].pop()
        with self.assertRaisesRegex(ValueError, "prompt suite"):
            compare(self.ref, self.test, 0.1)


if __name__ == "__main__":
    unittest.main()
