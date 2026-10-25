"""Synchronous chunk client: exact dispatched targets and actual-step feedback."""
import hashlib
import uuid

import numpy as np

from RTC.config import DEFAULT_K, DEFAULT_MODE, InferenceOptions


class ChunkClient:
    """Wrap an upstream WebsocketClientPolicy (or another .infer transport).

    predict returns the first k physical targets. At the next observation the
    caller supplies how many were actually executed; no latency is inferred.
    """
    def __init__(self, transport, *, mode=DEFAULT_MODE, k=DEFAULT_K, policy_seed=0):
        self.options = InferenceOptions(mode=mode, k=k)
        if type(policy_seed) is not int or policy_seed < 0:
            raise ValueError('policy_seed must be a nonnegative integer')
        self.transport = transport
        self.policy_seed = policy_seed
        self.session = uuid.uuid4().hex
        self.pending = None
        self.last_response = None
        self.active = False

    def reset(self):
        self.close()
        self.transport.infer(dict(_eval_session=self.session, reset=True,
            robo_name='robotwin', condition=self.options.mode, policy_seed=self.policy_seed))
        self.active = True

    def predict(self, observation, *, executed=None):
        if not self.active:
            raise ValueError('reset() is required before prediction')
        reserved = {'_eval_session', '_feedback', 'reset', '_close_session'}
        if reserved.intersection(observation):
            raise ValueError('Observation contains reserved protocol fields')
        request = dict(observation, _eval_session=self.session)
        if self.pending is None:
            if executed is not None:
                raise ValueError('First observation has no preceding executed chunk')
        else:
            if type(executed) is not int or not 1 <= executed <= self.options.k:
                raise ValueError('Supply the actual executed count in [1,k]')
            request['_feedback'] = dict(self.pending, executed=executed)
        try:
            response = self.transport.infer(request)
            actions = np.asarray(response['action'], dtype=np.float32)
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError('Malformed or nonfinite physical action block')
            block = response['_block']
            digest = hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
            if block['sent_sha256'] != digest:
                raise ValueError('Dispatched actions differ from the server cache')
            if not isinstance(block['norm_sha256'], str) or type(block['block_id']) is not int:
                raise ValueError('Malformed cache metadata')
            self.pending = dict(block)
            self.last_response = response
            return actions[:self.options.k].copy()
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise

    def close(self):
        was_active = self.active
        self.active = False
        self.pending = self.last_response = None
        if was_active:
            self.transport.infer(dict(_eval_session=self.session, _close_session=True))

    def __enter__(self):
        self.reset()
        return self

    def __exit__(self, *_):
        self.close()
