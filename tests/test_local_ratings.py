import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from openreview.local_reading import ratings
from openreview.local_reading.selection import VENUE, rated_selection


def paper(key):
    return dict(id=key, title='Test paper', abstract='A test.', decision_id='chair',
                url=f'https://openreview.net/forum?id={key}')


def reviews(key, scores):
    return [dict(forum=key, replyto=key, domain=VENUE, id=f'{key}_{n}',
                 invitations=[f'{VENUE}/Submission1/-/Official_Review'], readers=['everyone'],
                 content=dict(rating=dict(value=int(score)), confidence=dict(value=n+1)))
            for n, score in enumerate(scores)]


class RatingTests(unittest.TestCase):
    def test_groups_use_all_reviews_without_topic_thresholds(self):
        scores = dict(a='444', b='4344', c='443', d='44', e='4444', f='4442')
        accepted = {k: paper(k) for k in scores}
        notes = sum([reviews(k, s) for k, s in scores.items()], reviews('rejected', '444'))
        rows = ratings.select(accepted, notes)
        self.assertEqual([r['scores'] for r in rows], ['444', '4443'])
        self.assertEqual(rows[1]['reviews'][-1], [3, 2, 'b_1'])
        rows = ratings.select(accepted, notes, include_two=True)
        self.assertEqual(list(rated_selection(rows)), ['a', 'b', 'd'])
        self.assertTrue(rows[-1]['optional'])
        rows[0]['id'] = '../invalid'
        with self.assertRaises(ValueError):
            rated_selection(rows)

    def test_incomplete_or_invalid_review_fails_closed(self):
        accepted = {'a': paper('a')}
        notes = reviews('a', '444')
        for bad in [[], notes + notes, [dict(notes[0], domain='other')], [dict(notes[0], replyto='b')]]:
            with self.assertRaises(ValueError):
                ratings.select(accepted, bad)
        notes[-1]['content']['rating']['readers'] = ['private']
        with self.assertRaises(ValueError):
            ratings.select(accepted, notes, include_two=True)

    def test_download_checks_identity_before_installing_and_reuses_verified_pdf(self):
        client = Mock()
        response = Mock(status_code=200)
        client.session.get.return_value.__enter__ = Mock(return_value=response)
        client.session.get.return_value.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [b'%PDF-1.7\n%%EOF']
        with tempfile.TemporaryDirectory() as tmp, patch.object(ratings.subprocess, 'check_output') as text:
            root = Path(tmp)
            text.return_value = b'Unrelated'
            with self.assertRaises(ValueError):
                ratings.download(client, root, paper('a'))
            self.assertFalse(list(root.rglob('*.pdf')))
            text.return_value = b'TEST PAPER'
            ratings.download(client, root, paper('a'))
            ratings.download(client, root, paper('a'))
            self.assertEqual(client.session.get.call_count, 2)
            self.assertEqual((root / 'a/a.pdf').read_bytes(), b'%PDF-1.7\n%%EOF')
