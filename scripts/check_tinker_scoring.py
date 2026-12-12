"""Offline check of the Tinker scoring path (WSL): feed each item's own target tokens through score_and_write as if
generated, with and without the trailing stop token, and with the stop token stripped by the service. Every
item must come out exact and exact_ids in all four arms. No service calls."""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from algenv.data import read_jsonl  # noqa: E402
from algenv.evaluate import score_and_write  # noqa: E402
from algenv.train_tinker import END_LEN, HEADER_LEN, InklingCodec  # noqa: E402
from algenv.world import World  # noqa: E402

codec = InklingCodec()
sd = os.path.join(ROOT, 'data', 'exp1', 'seed900')
world = World.from_json(open(os.path.join(sd, 'world.json'), encoding='utf-8').read())
items = read_jsonl(os.path.join(sd, 'sparse', 'test_iid.jsonl'))[:40] + \
    read_jsonl(os.path.join(sd, 'sparse', 'test_depth.jsonl'))[-20:]
bad = 0
for arm in ('P', 'U', 'L', 'X'):
    tf, gens_with, gens_without = [], [], []
    for it in items:
        mi, w, ids, first = codec.supervised(it, arm)
        tgt = ids[first:]
        assert tgt[-1] == codec.eos_id, (tgt[-3:], codec.eos_id)
        wi = codec.word_index(it['targets'][arm], len(tgt) - HEADER_LEN - END_LEN)
        tf.append({'target_ids': np.asarray(tgt, np.int32), 'word_index': np.asarray(wi, np.int32),
                   'target_logprob': np.zeros(len(tgt), np.float32), 'argmax_ids': np.asarray(tgt, np.int32),
                   'topk_ids': np.zeros((len(tgt), 20), np.int32), 'topk_logprobs': np.zeros((len(tgt), 20), np.float32)})
        gens_with.append(list(tgt))
        gens_without.append(list(tgt[:-1]) + [codec.eos_id])   # what tinker_eval rebuilds when the stop is stripped
    header = [int(x) for x in tf[0]['target_ids'][:HEADER_LEN]]
    for label, gens in (('with_stop', gens_with), ('stop_readded', gens_without)):
        with tempfile.TemporaryDirectory() as d:
            exact_tf = np.ones(len(items), bool)
            s = score_and_write(items, 'check', world, arm, 'sparse', d, tf, exact_tf, gens, np.ones(len(items), bool),
                                eos_id=codec.eos_id, decode=codec.decode_body, strip_prefix=header)
        ok = s['exact'] == 1.0 and s['tf_gen_disagree'] == 0 and s['exec_match'] == 1.0
        bad += not ok
        print(arm, label, 'exact', s['exact'], 'exec', s['exec_match'], 'disagree', s['tf_gen_disagree'], 'OK' if ok else 'FAIL')
print('decoded example:', repr(codec.decode_body(gens_with[0][HEADER_LEN:-1])))
sys.exit(1 if bad else 0)
