import unittest
from scripts.deepmet_lstm import Vocab, tokenize
from scripts.prepare_strict_inputs import assign_folds
from lstm_shared.data_utils import split_thiols


class ProtocolTests(unittest.TestCase):
    def test_families_stay_together(self):
        rows = [{'family_id': str(i // 2)} for i in range(30)]
        assign_folds(rows)
        for fold in range(5):
            train, valid, test = split_thiols(rows, fold, 5)
            groups = [{r['family_id'] for r in part} for part in (train, valid, test)]
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])

    def test_training_vocabulary_excludes_unseen_token(self):
        vocab = Vocab(['CCS', 'SCCO'])
        self.assertNotIn('Br', vocab.stoi)
        self.assertEqual(tokenize('C[SH]Br'), ['C', '[SH]', 'Br'])


if __name__ == '__main__':
    unittest.main()
