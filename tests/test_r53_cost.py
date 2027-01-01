"""R53 tests with generated prefixes and in-memory billing fixtures only."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, mock_open, patch

from research.round53 import cost


def packets():
    return [['A',[[[1]+[0]*20+[0]*7+[1]*7+[0]*14,[0,1,0,0]],
                  [[0]*20+[1]+[0]*21+[1]*7,[0,0,0,1]]]],
            ['B',[[[1]*49,[1,1,1,1]]]]]


def fake(trace):
    class Predictor:
        def __init__(self, model, arm):
            self.calls = []
            trace.append(self.calls)

        def predict(self, xs):
            self.calls.append(deepcopy(xs))
            return [sum(row)/len(row) for row in xs]

    return SimpleNamespace(Forecaster=Predictor, ARMS=('one','two'),
                           fit=Mock(return_value={'one':.3}),
                           subset=lambda m,a:{a:m[a]})


class SequentialCost(TestCase):
    def test_four_week_clock_and_one_score_per_account(self):
        groups, trace = packets(), []
        with patch.object(cost,'_model',return_value=fake(trace)):
            observed = cost.score(groups,{},'one')
        expected = []
        self.assertEqual(len(trace),2)
        for k, (_,rows) in enumerate(groups):
            self.assertEqual(trace[k],[[x[:stop] for x,y in rows] for stop in (21,28,35,42)])
            for bits,ys in rows:
                expected.append(fmean((sum(bits[:stop])/stop-y)**2
                                      for stop,y in zip((21,28,35,42),ys)))
        self.assertEqual(observed,expected)

    def test_future_activity_invisible_before_release(self):
        trace, altered = [],packets()
        altered[0][1][0][0][35:42] = [1]*7
        altered[0][1][0][1][2] = 1
        altered[0][1][1][0][42:] = [0]*7
        altered[0][1][1][1][-1] = 0
        with patch.object(cost,'_model',return_value=fake(trace)):
            old = cost.score(packets(),{},'one')
            new = cost.score(altered,{},'one')
        self.assertEqual(trace[0][:3],trace[2][:3])
        self.assertNotEqual(trace[0][3][0],trace[2][3][0])
        self.assertEqual(trace[0][3][1],trace[2][3][1])
        self.assertEqual(trace[1],trace[3])
        self.assertEqual(old[-1],new[-1])
        self.assertNotEqual(old[1],new[1])

    def test_unaligned_or_invalid_forecasts_fail(self):
        m = fake([])
        with patch.object(cost,'_model',return_value=m):
            for values in ([.5],[.2,.3,.4],[.4,float('nan')],[.8,-.01]):
                m.Forecaster = Mock(return_value=SimpleNamespace(predict=lambda xs:values))
                with self.assertRaises(ValueError):
                    cost.score(packets(),{},'one')
            for bad in ([],[['A',[]]]):
                with self.assertRaises(ValueError):
                    cost.score(bad,{},'one')

    @skipUnless(find_spec('psutil'),'meter requires psutil')
    def test_service_loads_only_parameters_and_refit_sees_only_dev(self):
        m = fake([])
        groups = packets()
        dev = [['fit',[[[1]*21,1]]]]
        def encoded(x):
            return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
        scores = encoded(cost_score(m,groups))
        for phase in ('serve','full'):
            params = encoded({'one':.3} if phase=='serve' else dev)
            store = {Path('test/blocks'):encoded(groups),
                     Path('tmp/params' if phase=='serve' else 'dev/blocks'):params}
            log = mock_open()
            with (patch.object(cost,'_model',return_value=m),
                  patch.object(Path,'read_bytes',new=lambda path:store[path]),
                  patch.object(cost,'open',log,create=True),patch.object(cost.os,'fsync') as sync,
                  patch('builtins.print') as output):
                cost.worker('test',phase,'one','tmp/result')
            if phase=='full':
                m.fit.assert_called_once_with(dev,'one')
            else:
                m.fit.assert_not_called()
            log().write.assert_called_once_with(scores)
            log().flush.assert_called_once()
            sync.assert_called_once()
            counters = json.loads(output.call_args.args[0])
            self.assertEqual(counters['payload_bytes'],len(params)+len(encoded(groups)))
            self.assertEqual(counters['persisted_bytes'],len(scores))
            for key,data in [('source',encoded(groups)),('model',encoded({'one':.3})),('outcome',scores)]:
                self.assertEqual(counters[key],sha256(data).hexdigest())

    @skipUnless(find_spec('psutil'),'meter requires psutil')
    def test_r50_two_phase_repricing_and_tampering(self):
        from research.round50 import cost as base
        m = fake([])
        scores = {'one':[.125],'two':[.25]}
        model = {'one':.3,'two':.7}
        meta = {'counts':{'scored':1}}
        lock = {'development':{'stage':'dev'},'models':{'1':model}}
        report = dict(lock=cost.LOCK,test=meta,dev=lock['development'],status='PARTIAL',
                      release='BLOCKED',models={},scores={})
        for phase in ('serve','full'):
            timings = {}
            for i,arm in enumerate(m.ARMS):
                params = cost.encode(m.subset(model,arm))
                body = cost.encode(scores[arm])
                report['models'][arm] = cost.digest(params)
                report['scores'][arm] = cost.digest(body)
                timings[arm] = [dict(trial=t,position=(i-4*t)%len(m.ARMS),elapsed_ns=1000+i,
                    cpu_ns=800,fit_ns=30,peak_rss_bytes=12345,read_bytes=300,write_bytes=40,
                    persisted_bytes=len(body),payload_bytes=500+(len(params) if phase=='serve' else 60))
                    for t in range(3)]
            report[phase] = base.summarize(timings,m.ARMS,m.ARMS[1:])
        with patch.object(cost,'_model',return_value=m):
            self.assertEqual(cost.verify(report,scores,meta,lock),{'two':True})
            with self.assertRaises(ValueError):
                cost.verify(report,dict(scores,one=[.2]),meta,lock)
            report['full']['arms']['one']['runs'][1]['elapsed_ns'] += 50
            with self.assertRaises(ValueError):
                cost.verify(report,scores,meta,lock)


def cost_score(m,groups):
    with patch.object(cost,'_model',return_value=m):
        return cost.score(groups,{},'one')
