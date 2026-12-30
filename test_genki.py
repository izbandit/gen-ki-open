import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import genki


class Tests(unittest.TestCase):
    def setUp(self):
        self.cases = [{'id': 'example', 'prompt': '1+1', 'expected': '2'}]

    def test_exact_pass(self):
        report = genki.evaluate(self.cases, ['model-a'], lambda m, p: ' 2\n')
        self.assertTrue(report['all_passed'])
        self.assertEqual(report['counts'], {'pass': 1, 'fail': 0, 'error': 0})

    def test_two_models_same_wrong_answer(self):
        report = genki.evaluate(self.cases, ['model-a', 'model-b'], lambda m, p: '3')
        self.assertEqual(report['counts']['fail'], 2)
        self.assertFalse(report['all_passed'])

    def test_mixed_results(self):
        report = genki.evaluate(self.cases, ['model-a', 'model-b'], lambda m, p: '2' if m == 'model-a' else '3')
        self.assertEqual(report['expected_runs'], 2)
        self.assertEqual(report['counts'], {'pass': 1, 'fail': 1, 'error': 0})

    def test_error_not_pass(self):
        def offline(m, p):
            raise TimeoutError()
        report = genki.evaluate(self.cases, ['model-a'], offline)
        self.assertEqual(report['results'][0]['status'], 'error')
        self.assertFalse(report['all_passed'])

    def test_duplicate_models_rejected(self):
        with self.assertRaises(ValueError):
            genki.evaluate(self.cases, ['model-a', 'model-a'], lambda m, p: '2')

    def test_invalid_case_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cases.json'
            path.write_text(json.dumps(self.cases * 2))
            with self.assertRaises(ValueError):
                genki.load_cases(path)

    def test_empty_model_response(self):
        report = genki.evaluate(self.cases, ['model-a'], lambda m, p: '')
        self.assertEqual(report['counts']['error'], 1)

    def test_generate_rejects_bad_port_without_network(self):
        with patch.object(genki.OPENER, 'open') as opener:
            with self.assertRaises(ValueError):
                genki.generate('model-a', 'hello', port=0)
            opener.assert_not_called()

    def test_examples_are_valid(self):
        self.assertEqual(len(genki.load_cases(Path(__file__).with_name('cases.json'))), 5)


if __name__ == '__main__':
    unittest.main()
