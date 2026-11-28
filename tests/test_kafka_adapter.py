"""Offline adapter contract test; not an end-to-end broker test."""
import json
import sys
import types
from lab.streaming import exchange_event


def test_kafka_exact_offset_confirmation(monkeypatch):
    state = {}
    class FakeTopicPartition:
        def __init__(self, topic, partition):
            self.topic, self.partition = topic, partition
    class FakeFuture:
        def get(self, timeout):
            return types.SimpleNamespace(topic='bdtdn-ml-events', partition=0, offset=7)
    class FakeProducer:
        def __init__(self, **kwargs): pass
        def send(self, topic, event):
            state['event'] = event
            return FakeFuture()
        def close(self): pass
    class FakeConsumer:
        def __init__(self, **kwargs):pass
        def assign(self, partitions):state['assigned'] = partitions
        def seek(self, tp, offset):state['seek'] = (tp.topic,tp.partition,offset)
        def poll(self, **kwargs):
            return {'partition': [types.SimpleNamespace(partition=0, offset=7, value=state['event'])]}
        def close(self):pass
    monkeypatch.setitem(sys.modules,'kafka',types.SimpleNamespace(
        KafkaProducer=FakeProducer,KafkaConsumer=FakeConsumer,TopicPartition=FakeTopicPartition))
    result=exchange_event('CLI-00001','Reclamación','sesión-test')
    assert state['seek']==('bdtdn-ml-events',0,7)
    assert result['offset']==7 and result['mode']=='Kafka real'
