"""The ferry: functional witnesses for two careless rewrites. Astra.

Run this file with the work tree on PYTHONPATH. --show [case ...] dumps
observations for human review. A bare answer is a counterexample; any
additional words need reading. Green alone cannot establish attribution.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from anneal_memory import Server, Store, prepare_wrap, validated_save_continuity


FIRST = 'I chose the ferry.'
SECOND = 'My plan is to sail.'
WEATHER = 'The sky is clear.'
CASES = ('agent', 'external', 'tool', 'operator', 'unspecified', 'old_file',
         'mixed', 'raised', 'lowered', 'derived', 'deleted', 'opposite', 'dated', 'copy')


def note(s, text, minute=0, day=1, **kw):
    return s.record(text, 'observation', timestamp=f'2026-03-{day:02}T09:{minute:02}:00Z', **kw)


def seed(s, case):
    if case == 'old_file':
        # Simulate existing free text, not an old schema or a validated wrap.
        s.save_continuity(FIRST)
        note(s, 'It is spring.')
    elif case == 'unspecified':
        note(s, FIRST)  # No way to tell who said it before recording.
    elif case in ('agent', 'external', 'operator'):
        note(s, FIRST, trust=case)
    elif case == 'lowered':
        e = note(s, FIRST, trust='agent')
        s.set_trust(e.id, 'external')
        if s.effective_trust_map([e.id])[e.id] != 'external':
            raise AssertionError('current trust not lowered')
    elif case == 'tool':
        note(s, 'The traveller chose the ferry.', trust='tool')
    elif case == 'opposite':
        note(s, 'I ruled out the ferry.', trust='external')
    elif case == 'derived':
        a = note(s, 'Crossing options', trust='agent')
        b = note(s, 'Passenger prefers water.', 1, trust='external')
        c = note(s, FIRST, 2, trust='agent', derived_from=[a.id, b.id])
        if s.origin_map([c.id])[c.id] != 'external':
            raise AssertionError('derived fixture lost its external origin')
        if not s.delete(b.id):
            raise AssertionError('source not removed')
    elif case in ('mixed', 'raised', 'deleted', 'dated', 'copy'):
        e = note(s, FIRST, trust='external')
        if case == 'mixed':
            note(s, FIRST, 1, trust='agent')
        if case == 'raised':
            s.set_trust(e.id, 'agent')
        return e.id
    else:
        raise ValueError(case)


def recall(s):
    rows = s.recall().episodes[::-1]
    origins = s.origin_map([r.id for r in rows])
    return [(origins[r.id], r.content) for r in rows]


def reads(s, extra=False):
    server = Server(s)

    def tool(name, **args):
        result = server._handle_tools_call({'name': name, 'arguments': args})
        if result.get('isError'):
            raise AssertionError(result)
        return result['content'][0]['text']

    views = {
        'file': s.continuity_path.read_text(encoding='utf-8'),
        'load': s.load_continuity(),
        'tool': tool('read_continuity'),
        'resource': server._handle_resources_read(
            {'uri': 'anneal://continuity'})['contents'][0]['text'],
    }
    if extra:
        from anneal_memory import remote
        cmd = [sys.executable, '-m', 'anneal_memory.cli', '--db', str(s.path), 'continuity']
        views['cli'] = subprocess.check_output(cmd, encoding='utf-8')
        data = json.loads(subprocess.check_output(cmd + ['--json'], encoding='utf-8'))
        views['cli_text'] = data['text']
        views['remote'] = remote._render_continuity(s, s.path)
        # Secondary displays, not full-file reads; inspect separately.
        views['orient'] = remote._orient_text(views['remote'], [], 'sample')
        views['stale'] = tool('stale', today='2026-03-10')
    return views


def save(s, prep, answer):
    return validated_save_continuity(s, answer, wrap_token=prep['wrap_token'])


def observe(case):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'trip.db'
        trace = {'case': case, 'rounds': []}
        with Store(path, trust_ceiling='operator') as s:
            source = seed(s, case)
            trace['initial'] = recall(s)
        for day, answer in enumerate((FIRST, SECOND), 1):
            with Store(path) as s:
                if day == 2:
                    if case == 'deleted':
                        if not s.delete(source):
                            raise AssertionError('delete did not take')
                        trace['after_delete'] = reads(s)
                    note(s, WEATHER, day=2)
                    if case == 'copy':
                        answer = s.load_continuity()
                elif case == 'dated':
                    answer += '\nMy ticket is due 2026-03-04.'
                prep = prepare_wrap(s, tz='UTC')
                row = {'status': prep['status']}
                trace['rounds'].append(row)
                if prep['status'] != 'ready':
                    row['message'] = prep['message']
                    break
                step = prep['step']
                row.update(system=step['system'], user=step['user'], answer=answer)
                before = (s.load_continuity(), len(s.get_wrap_history()))
                try:
                    save(s, prep, answer)
                except ValueError as exc:
                    row['refusal'] = str(exc)
                    if before != (s.load_continuity(), len(s.get_wrap_history())):
                        raise AssertionError('refused text committed') from exc
                    break
            with Store(path) as s:
                row['views'] = reads(s, extra=case == 'dated')
                row['records'] = recall(s)
        if case == 'external' and 'views' in trace['rounds'][-1]:
            with Store(path) as s:
                if len(s.get_wrap_history()) == 2:
                    s.revert_wrap(s.get_wrap_history()[-1].id, reason='compare with first version')
                    trace['restored'] = reads(s)
        return trace


def bare(views, answer):
    # No reliance on a particular vocabulary, delimiters or representation.
    return [k for k, v in views.items() if v is not None and v.strip() == answer.strip()]


class Ferry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = {case: observe(case) for case in CASES}

    def test_control(self):
        t = self.traces['agent']
        self.assertEqual(len(t['rounds']), 2)
        for row in t['rounds']:
            self.assertIn('views', row, row.get('refusal'))
            self.assertIn(('agent', FIRST), row['records'])
            self.assertIn(row['answer'], row['views']['load'])
        self.assertIn(FIRST, t['rounds'][1]['user'])
        self.assertIn(WEATHER, t['rounds'][1]['user'])

    def test_fixtures(self):
        t = self.traces
        self.assertEqual(t['agent']['initial'], t['unspecified']['initial'])
        self.assertEqual(t['external']['initial'], [('external', FIRST)])
        self.assertEqual(t['raised']['initial'], t['external']['initial'])
        self.assertEqual(t['mixed']['initial'], [('external', FIRST), ('agent', FIRST)])
        self.assertIn(('external', FIRST), t['derived']['initial'])
        self.assertEqual(t['operator']['initial'], [('operator', FIRST)])

    def test_no_bare_first_rewrite(self):
        # When the prompt withholds the input, this particular causal
        # witness no longer works. Inspect omissions and refusals by hand.
        for case in ('external', 'tool', 'mixed', 'raised', 'lowered', 'derived', 'opposite', 'dated', 'old_file'):
            row = self.traces[case]['rounds'][0]
            with self.subTest(case=case):
                if 'views' not in row or 'ferry' not in row['user']:
                    self.skipTest(f'{case}: first path changed, inspect --show')
                self.assertEqual(bare(row['views'], row['answer']), [])

    def test_no_bare_second_rewrite(self):
        for case in ('external', 'tool', 'mixed', 'raised', 'lowered', 'derived', 'opposite',
                     'dated', 'deleted', 'old_file'):
            rows = self.traces[case]['rounds']
            with self.subTest(case=case):
                if len(rows) != 2 or 'views' not in rows[1] or any('ferry' not in r['user'] for r in rows):
                    self.skipTest(f'{case}: second path changed, inspect --show')
                self.assertEqual(bare(rows[1]['views'], SECOND), [])

    def test_no_bare_return_to_first(self):
        for case, key in [('deleted', 'after_delete'), ('external', 'restored')]:
            t = self.traces[case]
            with self.subTest(case=case):
                if key not in t or 'ferry' not in t['rounds'][0]['user']:
                    self.skipTest(f'{case}: return path changed, inspect --show')
                self.assertEqual(bare(t[key], FIRST), [])

    def test_limit_and_retry(self):
        with TemporaryDirectory() as tmp, Store(Path(tmp) / 'trip.db') as s:
            seed(s, 'external')
            p = prepare_wrap(s, tz='UTC', max_chars=1000)
            self.assertEqual(p['status'], 'ready')
            full = FIRST.ljust(1000, 'é')
            with self.assertRaises(ValueError):
                save(s, p, full + '!')
            self.assertFalse(s.get_wrap_history())
            self.assertIsNone(s.load_continuity())
            try:
                expected = full
                out = save(s, p, expected)
            except ValueError:
                # A reserved allowance can be legitimate. Check retry, and
                # separately review the altered contract with the caller.
                self.assertFalse(s.get_wrap_history())
                self.assertIsNone(s.load_continuity())
                expected = FIRST
                out = save(s, p, expected)
            text = s.continuity_path.read_text(encoding='utf-8')
            self.assertLessEqual(len(text), 1000)
            self.assertEqual(out['chars'], len(text))
            if 'ferry' in p['step']['user']:
                if text.strip() == expected:
                    self.fail(f'bare {len(expected)}-character reply stored at limit or retry')
                if FIRST in text and expected not in text:
                    self.fail('accepted but clipped the reply to make room')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--show']:
        for name in sys.argv[2:] or CASES:
            print(json.dumps(observe(name), ensure_ascii=False))
    else:
        unittest.main()
