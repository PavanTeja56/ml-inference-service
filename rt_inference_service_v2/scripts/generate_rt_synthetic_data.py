import os
import time
import random
from kafka import KafkaProducer
import json


def main():
    # Inside container: use kafka_v2:9094
    # From host: use host.docker.internal:29094 or localhost:29094
    kafka_bootstrap = os.getenv("RT_KAFKA_BOOTSTRAP_SERVERS", "kafka_v2:9094")
    input_topic = os.getenv("RT_KAFKA_INPUT_TOPIC", "rt-input-data-v2")
    msgs_per_sec = float(os.getenv("RT_MESSAGES_PER_SEC", "5"))

    producer = KafkaProducer(
        bootstrap_servers=kafka_bootstrap,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"Sending synthetic messages to {input_topic} via {kafka_bootstrap}...")

    try:
        while True:
            msg = {
                "feature_0": random.random(),
                "feature_1": random.random(),
                "feature_2": random.random(),
                "feature_3": random.random(),
            }
            producer.send(input_topic, value=msg)
            producer.flush()
            print("Sent:", msg)
            time.sleep(1.0 / msgs_per_sec)
    except KeyboardInterrupt:
        print("Stopping synthetic data generator...")
    finally:
        producer.close()


if __name__ == "__main__":
    main()
