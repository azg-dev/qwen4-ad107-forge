import io
import json
import unittest
from probe import case, capture


def event(obj):
    return b'data: ' + json.dumps(obj).encode() + b'\n\n'


class Fixtures(unittest.TestCase):
    def test_case_stable_paired_unique(self):
        p, answer = case('recall', 100, 50, 1)
        self.assertEqual((p, answer), case('recall', 100, 50, 1))
        self.assertEqual(p.count(answer), 1)
        self.assertIn(answer, p.splitlines()[51])
        self.assertNotEqual(p, case('recall', 100, 50, 2)[0])
        self.assertIsNone(case('speed', 100, 50, 1)[1])

    def test_fragmented_exact_recall_and_metrics(self):
        data = event({'choices': [{'delta': {'content': 'A'}}]}) + event({'choices': [{'delta': {'content': 'BC'}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 200, 'completion_tokens': 2}, 'timings': {'prompt_n': 200}}) + b'data: [DONE]\n'
        r = capture(io.BytesIO(data), iter([0,1,2,3,4,5,6,7]).__next__, 0, 'ABC')
        self.assertTrue(r['recall_exact'])
        self.assertEqual((r['actual_prompt_tokens'], r['actual_completion_tokens']), (200, 2))
        self.assertEqual(r['server_timings'], {'prompt_n': 200})

    def test_missing_usage_and_wrong_answer(self):
        data = event({'choices': [{'delta': {'content': 'ABC with extra'}, 'finish_reason': 'stop'}]}) + b'data: [DONE]\n'
        r = capture(io.BytesIO(data), lambda: 1, 0, 'ABC')
        self.assertFalse(r['recall_exact'])
        self.assertIsNone(r['actual_prompt_tokens'])

    def test_truncated_stream(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            capture(io.BytesIO(event({'choices': [{'delta': {'content': 'partial'}}]})), lambda: 1, 0, None)

    def test_size_limit(self):
        with self.assertRaisesRegex(ValueError, 'size limit'):
            capture(io.BytesIO(b'data: ' + b'x' * 65536), lambda: 1, 0, None)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            case('speed', 20001, 50, 1)


if __name__ == '__main__':
    unittest.main()
