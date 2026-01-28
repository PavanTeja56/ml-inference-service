from kafka import KafkaConsumer, KafkaProducer
import json
import logging
from typing import Callable, Any, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rt_kafka")


class KafkaService:
    def __init__(self, bootstrap_servers: str):
        self.bootstrap_servers = bootstrap_servers
        self._consumer: Optional[KafkaConsumer] = None
        self._producer: Optional[KafkaProducer] = None
        logger.info(f"KafkaService initialized with bootstrap_servers={bootstrap_servers}")

    def get_consumer(self, topic: str, group_id: str, auto_offset_reset: str = "earliest") -> KafkaConsumer:
        if self._consumer is None:
            logger.info(f"Creating KafkaConsumer for topic={topic}, group_id={group_id}")
            self._consumer = KafkaConsumer(
                topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=group_id,
                auto_offset_reset=auto_offset_reset,
                enable_auto_commit=True,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            )
        return self._consumer

    def get_producer(self) -> KafkaProducer:
        if self._producer is None:
            logger.info("Creating KafkaProducer")
            self._producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda v: v.encode("utf-8") if v is not None else None,
            )
        return self._producer

    def publish_message(self, topic: str, message_key: Optional[str], message_value: Any) -> None:
        try:
            producer = self.get_producer()
            producer.send(topic, key=message_key, value=message_value)
            producer.flush()
            logger.info(f"Published message to topic={topic}, key={message_key}")
        except Exception as exc:
            logger.exception(f"Error publishing message to topic={topic}: {exc}")

    def consume_messages(
        self,
        topic: str,
        group_id: str,
        process_message_func: Callable[[Any], None],
        auto_offset_reset: str = "earliest",
    ) -> None:
        consumer = self.get_consumer(topic, group_id, auto_offset_reset)
        logger.info(f"Starting consumer loop on topic={topic}, group_id={group_id}")
        try:
            for msg in consumer:
                try:
                    value = msg.value
                    process_message_func(value)
                except Exception as msg_exc:
                    logger.exception(f"Error processing consumed message: {msg_exc}")
        except Exception as exc:
            logger.exception(f"Kafka consume loop error: {exc}")
        finally:
            logger.info("Closing KafkaConsumer")
            consumer.close()
