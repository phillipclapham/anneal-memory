"""Size the next rewrite from public step fields alone. Synthetic stores, no model."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from anneal_memory import Store, prepare_wrap, validated_save_continuity


def save(store, package, reply):
    return validated_save_continuity(
        store, reply, wrap_token=package['wrap_token'], prepare_id=package['prepare_id'])


class WrapStepBudget(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'notes.db'

    def check_step(self, package, total, history, current):
        self.assertEqual(package['status'], 'ready')
        step = package['step']
        self.assertEqual(step['max_chars'], total)
        for key in ('prose_max_chars', 'sources', 'episode_sources'):
            self.assertIn(key, step.keys())  # avoid printing a whole long prompt on failure
        self.assertEqual(step['sources'], history)
        self.assertEqual(step['episode_sources'], current)
        n = step['prose_max_chars']
        self.assertIs(type(n), int)
        self.assertGreater(n, 0)
        if history:
            self.assertLess(n, total)
        else:
            self.assertEqual(n, total)
        self.assertIn(f'the hard limit is {n:,}', step['user'])
        return n

    def fill(self, store, package):
        # Do not reconstruct the notice to guess the limit. Both sides of the
        # boundary and the size of the resulting file must agree with the API.
        step = package['step']
        body = '🌒' * step['prose_max_chars']
        before = store.load_continuity()
        with self.assertRaises(ValueError):
            save(store, package, body + 'x')
        self.assertEqual(store.load_continuity(), before)
        save(store, package, '  ' + body + '\n')
        file = store.load_continuity()
        self.assertEqual(len(file), step['max_chars'])
        if step['sources']:
            head, separator, prose = file.partition('\n\n')
            self.assertIn('rewrite history includes: ' + ', '.join(step['sources']) + ' |', head)
            self.assertEqual((separator, prose), ('\n\n', body))
        else:
            self.assertEqual(file, body)

    def test_hand_saved_seed_then_agent_only(self):
        with Store(self.path) as store:
            store.save_continuity('Window boxes.')
            store.record('Plant peas.', 'decision')
            p = prepare_wrap(store, max_chars=3000)
            self.check_step(p, 3000, ['unknown'], [])
            self.fill(store, p)
            head = store.load_continuity().partition('\n\n')[0]
            store.record('Install netting.', 'decision')
            p = prepare_wrap(store, max_chars=3000)
            n = self.check_step(p, 3000, ['unknown'], [])
            body = 'a' * n
            save(store, p, (head + '\n\n') * 2 + body)
            self.assertEqual(store.load_continuity(), head + '\n\n' + body)

    def test_unmarked_including_an_agent_only_rewrite(self):
        with Store(self.path) as store:
            self.assertIsNone(prepare_wrap(store)['step'])
            for total in (1000, 3217):
                store.record(f'Plot size: {total}', 'observation')
                p = prepare_wrap(store, max_chars=total)
                self.check_step(p, total, [], [])
                self.fill(store, p)

    def test_current_is_neither_the_union_nor_a_difference_and_replays(self):
        with Store(self.path) as store:
            store.record('Forecast.', 'observation', trust='external',
                         timestamp='2025-01-09T12:01:00Z')
            store.record('Gauge.', 'observation', trust='tool',
                         timestamp='2025-01-09T12:02:00Z')
            first = prepare_wrap(store, tz='UTC', max_chars=2010)
            save(store, first, 'Wet.')
            store.record('Forecast again.', 'observation', trust='external',
                         timestamp='2025-01-09T12:03:00Z')
            store.record('Storm.', 'observation', trust='external',
                         timestamp='2025-01-09T12:04:00Z')
            p = prepare_wrap(store, tz='UTC', max_chars=2010, idempotency_key='rain')
            self.check_step(p, 2010, ['external', 'tool'], ['external'])
            store.record('New reading.', 'observation', trust='tool',
                         timestamp='2025-01-09T12:05:00Z')
        with Store(self.path) as store:
            retry = prepare_wrap(store, tz='UTC', max_chars=2010, idempotency_key='rain')
            self.check_step(retry, 2010, ['external', 'tool'], ['external'])
            self.assertEqual(retry['step'], p['step'] | {'steps_remaining': 1})
            self.fill(store, retry)
            following = prepare_wrap(store, tz='UTC', max_chars=2010)
            self.check_step(following, 2010, ['external', 'tool'], ['tool'])
            self.fill(store, following)

    def test_same_day_next_slice_does_not_tax_the_first(self):
        with Store(self.path) as store:
            store.record('x' * 400001, 'observation', timestamp='2025-01-10T02:00:00Z')
            store.record('Meter.', 'observation', timestamp='2025-01-10T03:00:00Z', trust='tool')
            first = prepare_wrap(store, tz='UTC', max_chars=1000)
            self.assertEqual(first['step']['chunks'], 2)
            self.check_step(first, 1000, [], [])
            self.fill(store, first)
            second = prepare_wrap(store, tz='UTC', max_chars=1000)
            self.check_step(second, 1000, ['tool'], ['tool'])
            self.fill(store, second)

    def test_origin_effective_trust_and_unknown_are_not_interchangeable(self):
        with Store(self.path, trust_ceiling='operator') as store:
            store.save_continuity('Old almanac.')
            report = store.record('Clearing.', 'observation', trust='external',
                                  timestamp='2025-01-09T12:06:00Z')
            store.set_trust(report.id, 'agent')
            estimate = store.record('Ten minutes.', 'observation',
                                    timestamp='2025-01-09T12:07:00Z')
            store.set_trust(estimate.id, 'tool')
            store.record('Postpone.', 'decision', trust='operator',
                         timestamp='2025-01-09T12:08:00Z')
            p = prepare_wrap(store, tz='UTC', max_chars=1429)
            current = ['external', 'operator', 'tool']
            self.check_step(p, 1429, current + ['unknown'], current)
            self.fill(store, p)

    def test_cli_json_can_size_an_exact_save(self):
        with Store(self.path) as store:
            store.save_continuity('Sundial.')
            store.record('Noon.', 'observation', trust='tool')
        result = subprocess.run(
            [sys.executable, '-m', 'anneal_memory.cli', '--db', str(self.path),
             'prepare-wrap', '--json', '--max-chars', '3000'],
            env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])},
            check=True, capture_output=True, text=True,
        )
        p = json.loads(result.stdout)
        self.check_step(p, 3000, ['tool', 'unknown'], ['tool'])
        with Store(self.path) as store:
            self.fill(store, p)
