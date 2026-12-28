"""Browser lease relay independent of navigation telemetry and disk logging.

The deadline uses a conservative robot monotonic clock anchor. Network delay
consumes the lease budget; a delayed SSH command cannot create a fresh 3s lease.
No ROS, SDK, motion commands or automatic task recovery are owned here.
"""
from sec_common.lifecycle import WorkerGroup
import json
import math
import queue
import threading
import textwrap
from .heartbeat_stream import LeaseStream
import time

REVISION = 'patrol_telemetry_decoupled_20261028'
LEASE_SECONDS = 3.0
RELAY_PERIOD = 0.2
# Transport patience only: the robot lease still expires after at most 3s.
# Avoid a costly TCP/SSH reconnect for a brief 1s latency spike.
SSH_TIMEOUT = 1.8


def remote_code(session, run_id, deadline, boot_id, sequence, guidance_id=None, guidance_until=0.):
    """Generate a Python 3.8 compatible, fail-closed lease-only transaction."""
    args = repr(dict(session=session, run_id=run_id, deadline=deadline,
                     boot_id=boot_id, sequence=sequence, guidance_id=guidance_id, guidance_until=guidance_until))
    return "args=" + args + "\n" + LEASE_TRANSACTION


LEASE_TRANSACTION = r"""
import json, os, time
from pathlib import Path
p = Path(args['session'])
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
now = time.monotonic()
result = dict(renewed=False, reason='clock_probe')

def guest_fields():
    return dict(guidance_id=args.get('guidance_id'),
                guidance_until=args.get('guidance_until',0.))
deadline = args['deadline']
if deadline is not None:
    status = json.loads((p/'navigation_status.json').read_text())
    if boot != args['boot_id']:
        result['reason'] = 'robot_rebooted'
    elif deadline <= now:
        result['reason'] = 'deadline_expired'
    elif (p/'STOP_NAV').exists() or (p/'SHUTDOWN').exists():
        result['reason'] = 'stop_requested'
    elif not status.get('motion_enabled') or status.get('run_id') != args['run_id']:
        result['reason'] = 'inactive_or_changed_run'
    else:
        try:
            old = json.loads((p/'lease.json').read_text())
        except (OSError, ValueError):
            old = {}
        old_deadline = old.get('monotonic', 0) + old.get('ttl', 0)
        same_run = old.get('run_id') == args['run_id']
        sequence = args['sequence']
        old_sequence = old.get('browser_sequence', -1)
        newer_receipt = type(sequence) is int and sequence > old_sequence
        if same_run and (not newer_receipt or old_deadline >= deadline):
            result['reason'] = 'newer_lease_already_present'
            # Guidance observation may cap the deadline for several receipts.
            # Guest proof has its own deadline and explicit zero revocation.
            # Never let an older receipt or another owner replace that proof.
            if (newer_receipt and args.get('guidance_id')
                    and args['guidance_id'] == old.get('guidance_id')
                    and old_deadline > time.monotonic()):
                proof=guest_fields()
                old.update(browser_sequence=sequence, **proof)
                temp = p/('lease.relay.%s.tmp' % os.getpid())
                temp.write_text(json.dumps(old))
                os.replace(str(temp), str(p/'lease.json'))
                result.update(renewed=True, reason='renewed', ttl_s=max(0., old_deadline-time.monotonic()))
        elif same_run and old.get('guidance_id') and old['guidance_id'] != args.get('guidance_id'):
            result['reason'] = 'guidance_owner_changed'
        else:
            # Re-read time after filesystem work; never extend the deadline.
            now = time.monotonic()
            remaining = min(3.0, deadline - now)
            if remaining > 0:
                lease = dict(run_id=args['run_id'], monotonic=now, ttl=remaining,
                             browser_sequence=args['sequence'], relay_revision='deduplicated_heartbeat_20261013')
                if args.get('guidance_id'):
                    lease.update(**guest_fields())
                temp = p/('lease.relay.%s.tmp' % os.getpid())
                temp.write_text(json.dumps(lease))
                os.replace(str(temp), str(p/'lease.json'))
                result.update(renewed=True, reason='renewed', ttl_s=remaining)
            else:
                result['reason'] = 'deadline_expired'
result.update(robot_monotonic=time.monotonic(), boot_id=boot)
result['guidance_remaining_s'] = max(0., args.get('guidance_until', 0.)-time.monotonic())
print(json.dumps(result))
"""


def worker_code():
    transaction = LEASE_TRANSACTION.replace("print(json.dumps(result))", "return result")
    return "import sys, json\ndef transact(args):\n" + textwrap.indent(transaction, "    ") + "\nfor line in sys.stdin:\n    try:\n        message = json.loads(line)\n        result = transact(message['args'])\n        reply = dict(request_id=message['request_id'], result=result)\n    except Exception as exc:\n        reply = dict(request_id=locals().get('message', {}).get('request_id'), error=type(exc).__name__)\n    print(json.dumps(reply), flush=True)\n"


class HeartbeatRelay:
    def __init__(self, robot, source):
        self.robot = robot
        self.source = source
        self.wakeup = threading.Event()
        self.anchor = None
        self.stream = LeaseStream(robot.host, worker_code()) if getattr(robot, "transport", None) is not None else None
        self.forwarded_receipt = None
        self.pending_requests = {}
        self.submitted_receipt = None
        self.events = queue.Queue(maxsize=256)
        self.dropped = 0
        self.last_outcome = None
        self.last_log = 0.0
        self.summary = dict(revision=REVISION, state='idle')
        self.last_failure = None
        self._workers = WorkerGroup(robot.shutdown, [('sec-heartbeat-log', self._write_events), ('sec-heartbeat-relay', self._run)])

    def start(self):
        self._workers.start()

    def close(self, timeout=3.0):
        self.wakeup.set()
        pending = self._workers.close(timeout)
        if self.stream is not None and not pending:
            self.stream.close()
        return pending

    def record(self, event, **values):
        row = dict(event=event, wall_time=time.time(), **values)
        try:
            self.events.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _write_events(self):
        path = self.robot.store.root/'diagnostics/heartbeat.jsonl'
        while not self.robot.shutdown.is_set() or not self.events.empty():
            try:
                row = self.events.get(timeout=.5)
            except queue.Empty:
                continue
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.stat().st_size > 5_000_000:
                    path.replace(path.with_suffix('.previous.jsonl'))
                row['dropped_events'] = self.dropped
                with path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            except OSError:
                self.dropped += 1

    def exchange(self, source):
        started = time.monotonic()
        age = started - source['received']
        if not 0 <= age < LEASE_SECONDS:
            return dict(state='browser_expired', browser_age_s=age)
        observed_until = source.get('observed_until', 0.0)
        # Patrol liveness is independent of display telemetry. Guest-guidance
        # ownership still requires fresh observation as well as its short proof.
        if source.get('guidance_id') and (not isinstance(observed_until, (int, float))
                or not math.isfinite(observed_until) or observed_until <= started):
            return dict(state='observer_stale', browser_age_s=age, renewed=False)
        # Only a newly received browser heartbeat can advance the lease.
        # Use server receipt identity, never a client-supplied sequence or clock.
        receipt = (source['session'], source['run_id'], source['sequence'], source['received'])
        if receipt == self.forwarded_receipt:
            return dict(state='waiting_browser', browser_age_s=age, renewed=False,
                        skipped_duplicate=True, sequence=source['sequence'])
        anchor = self.anchor
        if self.stream is not None and not self.stream.connected:
            anchor = None  # Reconnect always starts with a read-only clock probe.
        if anchor and started - anchor[1] > 10:
            anchor = None
        # robot timestamp was sampled BEFORE the workstation received its reply.
        # This offset underestimates robot time, so expiry is conservative even
        # with asymmetric latency. No synchronized wall clocks are required.
        local_deadline = source['received'] + LEASE_SECONDS
        if source.get('guidance_id'):
            local_deadline = min(local_deadline, observed_until)
        deadline = local_deadline + anchor[0] - anchor[1] if anchor else None
        guest_until = source.get('guidance_until', 0.)
        guest_deadline = guest_until + anchor[0] - anchor[1] if anchor and guest_until > started else 0.
        code = remote_code(source['session'], source['run_id'], deadline,
                           anchor[2] if anchor else None, source['sequence'], source.get('guidance_id'), guest_deadline)
        if self.stream is None:  # Injected in-memory adapter for offline tests.
            result = json.loads(self.robot.python(code, timeout=SSH_TIMEOUT))
        else:
            result = self.stream.request(dict(session=source['session'], run_id=source['run_id'],
                deadline=deadline, boot_id=anchor[2] if anchor else None,
                sequence=source['sequence'], guidance_id=source.get('guidance_id'), guidance_until=guest_deadline), timeout=SSH_TIMEOUT if anchor else 5.0)
        finished = time.monotonic()
        stamp = result['robot_monotonic']
        if not isinstance(stamp, (float, int)) or not math.isfinite(stamp):
            raise ValueError('Invalid robot monotonic clock')
        self.anchor = (stamp, finished, result['boot_id'])
        # Failed SSH exchanges, clock probes and reboot detection remain retryable.
        # A lost successful reply is safe to retry: robot-side deadline checks
        # reject duplicate/older leases without extending their expiry.
        if result['reason'] in ('renewed', 'newer_lease_already_present',
                                'inactive_or_changed_run', 'stop_requested',
                                'deadline_expired'):
            self.forwarded_receipt = receipt
        return dict(state=result['reason'], ssh_rtt_s=finished-started,
                    browser_age_s=finished-source['received'],
                    renewed=result['renewed'], ttl_s=result.get('ttl_s'),
                    guidance_remaining_s=result.get('guidance_remaining_s'))

    def pipeline_step(self, source):
        """Send fresh receipts while earlier replies are in flight.

        The robot still enforces the original absolute deadlines. Neither a
        delayed reply nor an unacknowledged packet is a permission to move.
        """
        now = time.monotonic()
        outcome = dict(state='pipeline_pending')
        try:
            if self.pending_requests and now-min(v[1] for v in self.pending_requests.values()) > SSH_TIMEOUT:
                raise TimeoutError('Heartbeat acknowledgement timeout')
            if not self.stream.connected:
                self.anchor = None
                self.pending_requests.clear()
                self.submitted_receipt = None
            for reply in self.stream.collect():
                sent_source, started, args = self.pending_requests.pop(reply['request_id'])
                result=reply['result'];finished=time.monotonic()
                stamp=result['robot_monotonic'];boot=result['boot_id']
                if type(stamp) not in (int,float) or not math.isfinite(stamp):
                    raise ValueError('Invalid robot monotonic clock')
                if self.anchor and self.anchor[2] != boot:
                    raise ValueError('Robot restarted; discard old channel')
                # Each bound underestimates robot time. Keep the tightest recent
                # bound; a delayed return packet must not poison the next proof.
                if (not self.anchor or finished-self.anchor[1]>10
                        or stamp-finished > self.anchor[0]-self.anchor[1]):
                    self.anchor=(stamp,finished,boot)
                rtt=finished-started
                outcome=dict(state=result['reason'],renewed=result['renewed'],ssh_rtt_s=rtt,
                    guidance_remaining_s=result.get('guidance_remaining_s'),
                    ack_run_id=sent_source['run_id'],ack_sequence=sent_source['sequence'])
                if (sent_source.get('guidance_id') or result['reason']!='renewed'):
                    self.record('relay_ack',session_id=sent_source['session_id'],run_id=sent_source['run_id'],
                        sequence=sent_source['sequence'],**outcome)
            if not source:
                return outcome
            age=now-source['received']
            if not 0<=age<LEASE_SECONDS:
                return dict(state='browser_expired',browser_age_s=age)
            observed=source.get('observed_until',0.)
            if source.get('guidance_id') and (type(observed) not in (int,float)
                    or not math.isfinite(observed) or observed<=now):
                return dict(state='observer_stale',renewed=False)
            receipt=(source['session'],source['run_id'],source['sequence'],source['received'])
            anchor=self.anchor if self.anchor and now-self.anchor[1]<=10 else None
            if anchor and receipt==self.submitted_receipt:
                return outcome
            # A single read-only probe establishes the clock after a reconnect.
            if not anchor and self.pending_requests:
                return outcome
            deadline=source['received']+LEASE_SECONDS
            if source.get('guidance_id'):deadline=min(deadline,observed)
            guest=source.get('guidance_until',0.)
            offset=anchor[0]-anchor[1] if anchor else 0.
            args=dict(session=source['session'],run_id=source['run_id'],
                deadline=deadline+offset if anchor else None,boot_id=anchor[2] if anchor else None,
                sequence=source['sequence'],guidance_id=source.get('guidance_id'),
                guidance_until=guest+offset if anchor and guest>now else 0.)
            started=time.monotonic()
            request_id=self.stream.submit(args)
            if request_id is not None:
                self.pending_requests[request_id]=(dict(source),started,args)
                if anchor:self.submitted_receipt=receipt
            return outcome
        except Exception:
            self.stream.close()
            self.anchor=None
            self.pending_requests.clear()
            self.submitted_receipt=None
            raise

    def _run(self):
        while not self.robot.shutdown.is_set():
            self.wakeup.clear()
            started = time.monotonic()
            source = self.source()
            result = dict(state='idle')
            if source or (self.stream is not None and self.pending_requests):
                try:
                    result = self.pipeline_step(source) if self.stream is not None else self.exchange(source)
                except Exception as exc:
                    result = dict(state='relay_error', error=str(exc)[-300:],
                                  ssh_rtt_s=time.monotonic()-started)
            if result['state'] == 'relay_error' or (
                    result['state'] == 'browser_expired' and result.get('browser_age_s', 99) < 5):
                self.last_failure = dict(state=result['state'], run_id=source['run_id'] if source else None,
                                         wall_time=time.time())
            self.summary = dict(revision=REVISION, transport='dedicated_ssh_stream',
                                last_failure=self.last_failure, **result)
            outcome = result['state']
            if ((outcome != self.last_outcome and outcome not in ('pipeline_pending','renewed'))
                    or (source and started-self.last_log >= 1)):
                self.record('relay', session_id=source['session_id'] if source else None,
                            run_id=source['run_id'] if source else None, **result)
                self.last_log = started
                self.last_outcome = outcome
            # New owner receipts wake the relay immediately. A 200 ms timer
            # alone can consume most of the 350 ms camera evidence budget.
            delay = .02 if self.stream is not None else max(.02, RELAY_PERIOD-(time.monotonic()-started))
            self.wakeup.wait(delay)

        if self.stream is not None:
            self.stream.close()
