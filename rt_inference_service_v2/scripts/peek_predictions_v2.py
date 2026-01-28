import os
from kafka import KafkaConsumer
import json


def main():
    kafka_bootstrap = os.getenv("RT_KAFKA_BOOTSTRAP_SERVERS", "host.docker.internal:29094")
    output_topic = os.getenv("RT_KAFKA_OUTPUT_TOPIC", "rt-output-predictions-v2")

    consumer = KafkaConsumer(
        output_topic,
        bootstrap_servers=kafka_bootstrap,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
    )

    print(f"Listening on {output_topic} from {kafka_bootstrap}...")
    for msg in consumer:
        print("Received:", msg.value)


if __name__ == "__main__":
    main()
