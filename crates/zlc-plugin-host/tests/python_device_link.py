"""A device whose instrument goes away and is reconnected, and a Stop that finds it busy: the host's one
answer for every device type (zlc_plugin.link, zlc_plugin.host.Instance).

The real plugin host -- its reader loop, its lane, its concurrent calls -- over an in-memory channel,
with a driver over one session of an instrument that can be dropped, unplugged and switched off.
"""
import itertools
import logging
import pathlib
import queue
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.authoring import AuthoringField, TunableField, TuneRefused
from zlc_plugin import host
from zlc_plugin.declare import Command, DeviceType

LABELS = {'frequency': ('Frequency', 'Hz'), 'power': ('Power', 'dBm'), 'output': ('Output enabled', None)}


class Bench:
    """The instrument: what it is set to, whether it is there, and the one session it answers."""

    def __init__(self):
        self.settings = {'frequency': 80e6, 'power': 10.0, 'output': True}
        self.serial = 'A1'
        self.there = True
        self.session = None
        self.sessions = itertools.count(1)
        #: What was tried and done, in order; ``tried``: the session of each try to make it safe.
        self.opens, self.closes, self.asked, self.done, self.tried = 0, 0, 0, [], []
        #: Held closed, a tune waits here (``busy`` says that one does).
        self.free, self.busy = threading.Event(), threading.Event()
        self.free.set()

    def drop(self):
        """The cable is out for a moment: its session is over, its settings are not."""
        self.session = None

    def lose_power(self):
        self.settings = {'frequency': 1e3, 'power': 0.0, 'output': False}
        self.drop()

    def unplug(self):
        self.there = False
        self.drop()


class Source:
    """A driver over one session: what it last read or set is what it knows."""

    session_settings = ('window',)

    def __init__(self, bench):
        bench.opens += 1
        if not bench.there:
            raise OSError('no such instrument')
        self.bench, self.session = bench, next(bench.sessions)
        bench.session = self.session
        self.window, self.capturing, self.known = 100e6, False, {}
        self.tunable_values()

    def _link(self):
        if self.bench.session != self.session:
            raise OSError('the connection for this session has been lost')

    def close(self):
        self.bench.closes += 1
        self._link()

    def connected(self):
        self.bench.asked += 1
        self._link()
        return True

    def device_info(self):
        return {'vendor': 'Test', 'model': 'Source', 'serial': self.bench.serial}

    def known_settings(self):
        return {**self.known, 'window': self.window}

    def tunable_values(self):
        self._link()
        self.known = dict(self.bench.settings)
        return dict(self.known)

    def tunable_fields(self):
        return tuple(TunableField(AuthoringField(name, 'bool' if name == 'output' else 'float', label, None if unit else False, unit=unit),
                                  self.known[name], True, (name,)) for name, (label, unit) in LABELS.items())

    def settings_provenance(self):
        return {}

    def tune(self, name, value):
        if name == 'window':
            self.window = value
            return value
        if name == 'frequency' and self.window is not None and value > self.window:
            raise TuneRefused(f'{value} is above the window')
        self._link()
        self.bench.busy.set()
        self.bench.free.wait(5)
        self._link()
        self.bench.done.append((name, value))
        self.bench.settings[name] = self.known[name] = value
        return value

    def snapshot(self, within=None):
        return {'values': self.tunable_values() if within is None or within > 0 else dict(self.known),
                **({} if within is None or within > 0 else {'read_at': 'before'})}

    def make_safe(self, output):
        self.bench.tried.append(self.session)
        self.known.pop('output', None)  # not known until it is read back
        self._link()
        self.bench.done.append(('make_safe', output))
        self.bench.settings['output'] = self.known['output'] = False

    def reset(self):
        self._link()
        self.bench.done.append(('reset', None))

    def broken(self):
        raise RuntimeError('the instrument reports an overload')

    # A capture, as a camera's.
    def arm(self):
        self._link()
        self.bench.done.append(('arm', None))
        self.capturing = True

    def capture_state(self):
        return 'armed' if self.capturing else None

    def read_frame_records(self):
        self._link()
        return []


class Failed(Exception):
    def __init__(self, error):
        super().__init__(error['message'])
        self.kind = error['kind']


class Core:
    """The core's end of the channel."""

    def __init__(self, declared):
        self.inbox, self.ids = queue.Queue(), itertools.count(1)
        self.said, self.answers, self.events = threading.Condition(), {}, []
        self.process = host.Process(self)
        with patch.object(host, 'find', lambda type_id, module: declared):
            self.serving = threading.Thread(target=self.process.serve, daemon=True)
            self.serving.start()
            self.call('open', type_id=declared.type_id, module='test', parameters={})

    def receive(self):
        return self.inbox.get()

    def send(self, message):
        with self.said:
            if message['t'] == 'res':
                self.answers[message['id']] = message
            else:
                self.events.append((message['op'], message['p']))
            self.said.notify_all()

    def ask(self, op, **params):
        identity = next(self.ids)
        self.inbox.put({'t': 'req', 'id': identity, 'op': op, 'p': {'instance': 'rf', **params}, 'blocks': []})
        return identity

    def answer(self, identity):
        with self.said:
            assert self.said.wait_for(lambda: identity in self.answers, 5), f'request {identity} was not answered'
        message = self.answers[identity]
        if 'error' in message:
            raise Failed(message['error'])
        return message['ok']

    def call(self, op, **params):
        return self.answer(self.ask(op, **params))

    def spi(self, method, *args):
        return self.call('spi', method=method, args=list(args), kwargs={})

    def link(self, count=0):
        """What was said of the device's link, once there are ``count`` of it."""

        told = lambda: [params for op, params in self.events if op == 'device.link']  # noqa: E731
        with self.said:
            assert self.said.wait_for(lambda: len(told()) >= count, 5), told()
            return told()

    def close(self):
        self.inbox.put(None)
        self.serving.join(10)


class DeviceLink(unittest.TestCase):
    def setUp(self):
        self.bench = Bench()
        self.core = self.opened(Source)

    def opened(self, driver):
        core = Core(DeviceType('rf.test', 'rf', None, (), lambda key, values: driver(self.bench),
                               commands=(Command('reset', 'Reset it', 'reset'),)))
        self.addCleanup(core.close)
        self.addCleanup(self.bench.free.set)
        return core

    def refused(self, kind, words, ask, *args, **params):
        with self.assertRaises(Failed) as failed:
            ask(*args, **params)
        self.assertEqual(failed.exception.kind, kind, failed.exception)
        for word in words if isinstance(words, tuple) else (words,):
            self.assertIn(word, str(failed.exception))
        return str(failed.exception)

    # -------------------------------------------------------- it goes away
    def test_a_device_that_went_away_says_so_and_waits_for_the_operator(self):
        self.bench.drop()
        self.refused('failed', ('rf is disconnected', 'has been lost', 'Reconnect it in the Device Manager'), self.core.call, 'values')
        (lost,) = self.core.link()
        self.assertEqual((lost['instance'], lost['state'], lost['call']), ('rf', 'lost', 'values'))
        self.assertIn('has been lost', lost['error'])
        self.assertGreaterEqual(self.bench.closes, 1, 'its dead session is let go')
        # Nothing opens it again, or asks it anything, whatever is asked of it here.
        asked = self.bench.asked
        self.refused('failed', 'rf is disconnected', self.core.call, 'tune', field='power', value=1.0)
        self.refused('failed', 'rf is disconnected', self.core.spi, 'read_frame_records')
        self.refused('failed', 'rf is disconnected', self.core.call, 'fields')
        self.assertEqual((self.bench.opens, self.bench.asked, self.bench.done), (1, asked, []))
        self.assertEqual(self.core.call('reconnect'), {})
        self.assertEqual(self.core.link()[1], {'instance': 'rf', 'state': 'back'}, 'it came back as it was')
        self.assertEqual((self.core.call('values')['values'], self.bench.opens), (self.bench.settings, 2))
        self.assertEqual(self.core.call('tune', field='power', value=1.0), 1.0)
        self.assertEqual(self.bench.done, [('power', 1.0)], 'what was asked meanwhile is not done later')

    def test_reconnect_says_which_settings_changed_and_sets_none(self):
        self.bench.lose_power()
        self.refused('failed', 'rf is disconnected', self.core.call, 'tune', field='frequency', value=81e6)
        self.core.call('reconnect')
        self.assertEqual(self.core.link()[1]['changed'], ['Frequency 80000000 Hz -> 1000 Hz', 'Power 10 dBm -> 0 dBm', 'Output enabled on -> off'])
        self.assertEqual((self.bench.done, self.bench.settings['output']), ([], False), 'nothing was set, and no output switched on')

    def test_what_a_session_starts_with_is_put_back(self):
        self.core.call('tune', field='window', value=90e6)
        self.bench.drop()
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.core.call('reconnect')
        self.refused('refused', 'above the window', self.core.call, 'tune', field='frequency', value=95e6)
        self.assertEqual(self.core.link()[1], {'instance': 'rf', 'state': 'back'})
        self.core.call('tune', field='window', value=None)  # left open
        self.bench.drop()
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.core.call('reconnect')
        self.assertEqual(self.core.call('tune', field='frequency', value=120e6), 120e6)
        self.assertEqual(self.core.link()[3], {'instance': 'rf', 'state': 'back'})

    def test_a_connected_device_is_not_opened_again_and_says_that_it_is_connected(self):
        self.assertEqual((self.core.call('reconnect'), self.bench.opens), ({}, 1))
        self.assertEqual(self.core.link(), [{'instance': 'rf', 'state': 'back'}])

    def test_an_absent_device_says_why_it_did_not_reconnect_and_stays_disconnected(self):
        self.bench.unplug()
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.refused('failed', 'no such instrument', self.core.call, 'reconnect')
        self.refused('failed', ('rf is disconnected', 'no such instrument'), self.core.call, 'values')
        lost = self.core.link()[1]
        self.assertEqual((len(self.core.link()), lost['state'], lost['call']), (2, 'lost', 'reconnect'))
        self.assertIn('no such instrument', lost['error'])
        self.bench.there = True
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.core.call('reconnect')
        self.assertEqual(self.core.link()[2], {'instance': 'rf', 'state': 'back'}, 'compared with what it was before it went away')

    def test_another_instrument_in_its_place_is_not_taken_for_it(self):
        self.bench.serial = 'B2'
        self.bench.drop()
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.refused('failed', ('another instrument', 'serial B2, not A1'), self.core.call, 'reconnect')
        self.refused('failed', 'rf is disconnected', self.core.call, 'values')
        self.bench.serial = 'A1'
        self.core.call('reconnect')
        self.assertEqual(self.core.link()[2]['state'], 'back')

    def test_a_disconnected_device_closes(self):
        self.bench.unplug()
        self.refused('failed', 'disconnected', self.core.call, 'values')
        self.assertEqual(self.core.call('close'), {'state': 'closed'})

    def test_what_a_driver_says_as_it_opens_its_device_is_in_that_devices_log(self):
        class Telling(Source):
            """Its lines carry it, by what it says it is once it is open."""

            def __init__(self, bench):
                log = logging.getLogger('zlc_atom.devices.test')
                log.info('a library was loaded')
                log.info('SLOW a message takes 0.30 s', extra={'device': bench.serial})
                super().__init__(bench)
                self.identity = bench.serial
        core = self.opened(Telling)
        lines = lambda: [params['line'].split(' ', 1)[1] for op, params in core.events if op == 'device.log']  # noqa: E731
        said = 'SLOW a message takes 0.30 s device=A1'
        self.assertEqual(lines(), [said])
        self.bench.drop()
        self.refused('failed', 'rf is disconnected', core.call, 'values')
        core.call('reconnect')
        self.assertEqual(lines(), [said, said])
        logging.getLogger('zlc_atom.devices.test').info('another', extra={'device': 'B2'})
        self.assertEqual(lines(), [said, said])

    # -------------------------------------------------------- it was never gone
    def test_a_failure_of_an_instrument_that_answers_is_its_own(self):
        self.refused('failed', 'overload', self.core.spi, 'broken')
        self.assertEqual((self.bench.asked, self.bench.opens, self.core.link()), (1, 1, []))
        # A value this program refuses says nothing of the link, which is not asked about.
        self.refused('refused', 'above the window', self.core.call, 'tune', field='frequency', value=1e9)
        self.assertEqual(self.bench.asked, 1)

    def test_a_driver_that_says_nothing_of_its_link_is_left_alone(self):
        class Card(Source):
            connected = None
        core = self.opened(Card)
        opens = self.bench.opens
        self.bench.drop()
        self.refused('failed', 'has been lost', core.call, 'values')
        self.assertEqual((self.bench.opens, core.link()), (opens, []))

    # -------------------------------------------------------- Stop all
    def busy(self):
        """A tune the device is in, until ``bench.free``."""

        self.bench.busy.clear()
        self.bench.free.clear()
        tune = self.core.ask('tune', field='frequency', value=81e6)
        self.assertTrue(self.bench.busy.wait(5))
        return tune

    def test_stop_all_reaches_a_busy_device_and_cancels_what_still_waits(self):
        tune = self.busy()
        waiting = [self.core.ask('tune', field='output', value=True), self.core.ask('spi', method='tune', args=['output', True], kwargs={}),
                   self.core.ask('command', name='reset', params={})]
        reading = self.core.ask('values')
        self.core.call('make_safe', output='rf')
        self.assertEqual(self.bench.done, [('make_safe', 'rf')], 'it did not wait for the call the device is in')
        self.bench.free.set()
        self.assertEqual(self.core.answer(tune), 81e6)
        for identity in waiting:
            self.refused('cancelled', 'still waited when Stop was asked', self.core.answer, identity)
        self.assertFalse(self.core.answer(reading)['values']['output'])
        self.assertEqual(self.bench.done, [('make_safe', 'rf'), ('frequency', 81e6)])
        self.assertIs(self.core.call('tune', field='output', value=True), True, 'one asked after it is the operator again')

    def test_a_setting_overtaken_on_the_way_by_stop_all_is_cancelled_too(self):
        early = next(self.core.ids)
        self.core.call('make_safe', output='rf')
        self.core.inbox.put({'t': 'req', 'id': early, 'op': 'tune', 'p': {'instance': 'rf', 'field': 'output', 'value': True}, 'blocks': []})
        self.refused('cancelled', 'still waited', self.core.answer, early)
        self.assertFalse(self.bench.settings['output'])

    def test_stop_all_alone_opens_a_disconnected_device_and_says_what_it_could_not_do(self):
        # Found gone by the Stop itself, and known to be gone before it.
        for known in (False, True):
            self.bench.settings['output'] = True
            self.bench.drop()
            if known:
                self.refused('failed', 'rf is disconnected', self.core.call, 'values')
            self.core.call('make_safe', output='rf')
            self.assertEqual((self.bench.done.pop(), self.bench.settings['output']), (('make_safe', 'rf'), False))
            self.assertEqual([said['state'] for said in self.core.link()[-2:]], ['lost', 'back'])
            self.assertEqual(len(self.bench.tried), len(set(self.bench.tried)), 'a session found dead is not tried again')
        self.bench.settings['output'] = True
        self.bench.unplug()
        self.refused('failed', ('rf is disconnected', 'no such instrument'), self.core.call, 'make_safe', output='rf')
        self.bench.there = True
        self.core.call('reconnect')
        self.assertTrue(self.bench.settings['output'], 'a Stop said as not done is not done later, unasked')

    def test_stop_all_that_finds_the_device_gone_leaves_what_it_was_set_to_for_reconnect(self):
        self.bench.unplug()
        self.refused('failed', 'rf is disconnected', self.core.call, 'make_safe', output='rf')
        self.bench.there = True
        self.bench.lose_power()
        self.core.call('reconnect')
        self.assertIn('Output enabled on -> off', self.core.link()[-1]['changed'])

    def test_stop_all_waits_for_a_device_being_closed_to_be_opened_again(self):
        instance = self.core.process.instances['rf']
        adapter, instance.adapter = instance.adapter, None  # its lane has just let go of the dead session
        try:
            self.assertFalse(instance.dispatch_concurrent({'id': 99, 'op': 'make_safe', 'p': {'output': 'rf'}}))
        finally:
            instance.adapter = adapter

    # -------------------------------------------------------- what a measurement begins with
    def test_the_settings_a_measurement_begins_with_come_in_time_from_a_busy_device(self):
        tune = self.busy()
        began = time.monotonic()
        said = self.core.call('snapshot', within_ms=100)
        self.assertEqual((said['values']['power'], said['read_at']), (10.0, 'before'))
        self.assertLess(time.monotonic() - began, 1.0)
        self.bench.free.set()
        self.core.answer(tune)
        # One the lane comes to in time is read, and answered once.
        said = self.core.call('snapshot', within_ms=100)
        self.assertEqual((said['values']['frequency'], 'read_at' in said), (81e6, False))
        time.sleep(0.15)
        self.assertEqual(self.core.call('values')['values']['frequency'], 81e6)


if __name__ == '__main__':
    unittest.main()
