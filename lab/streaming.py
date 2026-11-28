"""Kafka adapter: explicit broker acknowledgement + exact-offset consumer verification.

Kafka confirmation is not inferred from an open TCP port or a successful send.
The producer returns topic, partition and offset; a consumer seeks to that exact
record and verifies its unique ID. Local contingency is always opt-in.
"""
import json
import os
import time
import uuid

BROKER = os.getenv('KAFKA_BOOTSTRAP', 'kafka:9092')
TOPIC = os.getenv('KAFKA_TOPIC', 'bdtdn-ml-events')


def exchange_event(customer_id, event_type, session_id, timeout_seconds=18):
    """Publish and verify actual consumption of the specific Kafka record."""
    from kafka import KafkaProducer, KafkaConsumer, TopicPartition

    event = {
        'id': str(uuid.uuid4()),
        'session_id': session_id,
        'customer_id': customer_id,
        'event_type': event_type,
        'timestamp_utc': int(time.time()),
    }
    producer = None
    consumer = None
    try:
        producer = KafkaProducer(
            bootstrap_servers=[BROKER],
            value_serializer=lambda obj: json.dumps(obj, ensure_ascii=False).encode('utf-8'),
            acks='all',
            retries=3,
            request_timeout_ms=10000,
            max_block_ms=15000,
        )
        receipt = producer.send(TOPIC, event).get(timeout=15)
        tp = TopicPartition(receipt.topic, receipt.partition)
        consumer = KafkaConsumer(
            bootstrap_servers=[BROKER],
            group_id=None,
            enable_auto_commit=False,
            auto_offset_reset='none',
            value_deserializer=lambda raw: json.loads(raw.decode('utf-8')),
            request_timeout_ms=12000,
        )
        # Explicit partition assignment avoids subscription/rebalance races.
        consumer.assign([tp])
        # Seek to the exact offset acknowledged by the broker. No old
        # messages from other student sessions need to be scanned.
        consumer.seek(tp, receipt.offset)
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            batches = consumer.poll(timeout_ms=750, max_records=20)
            for messages in batches.values():
                for msg in messages:
                    if msg.partition == receipt.partition and msg.offset == receipt.offset:
                        if msg.value.get('id') != event['id']:
                            raise RuntimeError('El mensaje leído no coincide con el evento publicado')
                        return {
                            **event,
                            'mode': 'Kafka real',
                            'partition': msg.partition,
                            'offset': msg.offset,
                        }
        raise RuntimeError(
            f'Publicación confirmada en partición {receipt.partition}, offset {receipt.offset}, '
            'pero el consumidor no pudo leer ese registro dentro del plazo'
        )
    finally:
        if consumer is not None:
            consumer.close()
        if producer is not None:
            producer.close()


def local_replay(customer_id, event_type, session_id):
    return {
        'id': str(uuid.uuid4()),
        'session_id': session_id,
        'customer_id': customer_id,
        'event_type': event_type,
        'timestamp_utc': int(time.time()),
        'mode': 'CONTINGENCIA: simulación local; no utilizó Kafka',
        'partition': None,
        'offset': None,
    }
