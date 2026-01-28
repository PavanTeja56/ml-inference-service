from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
import os
import threading
import time
from typing import Optional, Any, Dict
import uvicorn

from rt_app.kafka_client import KafkaService
from rt_app.model_loader import MLflowModelLoader
from rt_app.prediction_service import PredictionService


app = FastAPI()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rt_app")

rt_kafka_service: Optional[KafkaService] = None
rt_mlflow_loader: Optional[MLflowModelLoader] = None
rt_prediction_service: Optional[PredictionService] = None

rt_consumer_thread: Optional[threading.Thread] = None
rt_shutdown_flag = False


def _process_kafka_message(message_value: Dict[str, Any]) -> None:
    global rt_prediction_service, rt_kafka_service

    if rt_prediction_service is None or rt_kafka_service is None:
        logger.warning("PredictionService or KafkaService not initialized yet")
        return

    try:
        df = rt_prediction_service.preprocess_data(message_value)
        preds = rt_prediction_service.predict(df)
        prediction = preds[0] if preds else None

        output_topic = os.getenv("RT_KAFKA_OUTPUT_TOPIC", "rt-output-predictions-v2")

        enriched_message = {
            "features": message_value,
            "prediction": prediction,
            "timestamp": time.time(),
        }

        rt_kafka_service.publish_message(
            topic=output_topic,
            message_key=None,
            message_value=enriched_message,
        )
        logger.info(f"Processed message and published prediction to {output_topic}")
    except Exception as exc:
        logger.exception(f"Error in _process_kafka_message: {exc}")


def _start_consumer_loop():
    global rt_kafka_service, rt_shutdown_flag

    input_topic = os.getenv("RT_KAFKA_INPUT_TOPIC", "rt-input-data-v2")
    consumer_group = os.getenv("RT_KAFKA_CONSUMER_GROUP", "rt-infer-group-v2")
    max_attempts = int(os.getenv("RT_KAFKA_CONNECT_RETRIES", "20"))
    initial_delay = float(os.getenv("RT_KAFKA_CONNECT_DELAY_SEC", "1.0"))

    attempt = 0
    delay = initial_delay

    while attempt < max_attempts and not rt_shutdown_flag:
        try:
            logger.info(
                f"Starting Kafka consumer loop on topic={input_topic}, "
                f"group={consumer_group}, attempt={attempt+1}/{max_attempts}"
            )
            rt_kafka_service.consume_messages(
                topic=input_topic,
                group_id=consumer_group,
                process_message_func=_process_kafka_message,
                auto_offset_reset="earliest",
            )
            # If consume_messages ever returns, break the loop
            logger.info("Kafka consumer loop exited normally")
            return
        except Exception as exc:
            attempt += 1
            logger.exception(f"Consumer loop crashed (attempt {attempt}): {exc}")
            if attempt >= max_attempts or rt_shutdown_flag:
                logger.error("Max Kafka connection attempts reached, giving up.")
                break
            logger.info(f"Retrying Kafka connection in {delay:.1f} seconds...")
            time.sleep(delay)
            # Optional: simple backoff
            delay = min(delay * 2, 30.0)


@asynccontextmanager
async def rt_lifespan(app: FastAPI):
    global rt_kafka_service, rt_mlflow_loader, rt_prediction_service, rt_consumer_thread, rt_shutdown_flag

    logger.info("rt-ml-infer-v2 starting up...")

    # Load configuration from env
    kafka_bootstrap = os.getenv("RT_KAFKA_BOOTSTRAP_SERVERS", "kafka_v2:9094")
    mlflow_uri = os.getenv("RT_MLFLOW_TRACKING_URI", "http://mlflow_server_v2:5000")
    mlflow_model_name = os.getenv("RT_MLFLOW_MODEL_NAME", "rt_churn_prediction_model_v2")
    mlflow_model_version_or_stage = os.getenv("RT_MLFLOW_MODEL_VERSION_OR_STAGE", "1")

    # Initialize Kafka service
    rt_kafka_service = KafkaService(bootstrap_servers=kafka_bootstrap)

    # Initialize MLflow loader and load model
    rt_mlflow_loader = MLflowModelLoader(
        tracking_uri=mlflow_uri,
        model_name=mlflow_model_name,
        model_version_or_stage=mlflow_model_version_or_stage,
    )
    try:
        rt_mlflow_loader.load_model()
        model = rt_mlflow_loader.get_model()
    except Exception:
        model = None
        logger.error("Model could not be loaded; service will still run but /health will show model_loaded=false")

    if model is not None:
        rt_prediction_service = PredictionService(model=model)

        # Start consumer loop in background thread
        rt_shutdown_flag = False
        rt_consumer_thread = threading.Thread(
            target=_start_consumer_loop,
            name="rt_kafka_consumer_thread",
            daemon=True,
        )
        rt_consumer_thread.start()
    else:
        rt_prediction_service = None

    try:
        yield
    finally:
        logger.info("rt-ml-infer-v2 shutting down...")
        rt_shutdown_flag = True
        if rt_consumer_thread is not None and rt_consumer_thread.is_alive():
            logger.info("Waiting for consumer thread to finish...")
            # No direct stop for KafkaConsumer loop; in practice you would close consumer
            # here via a custom flag. For now, just log.
        if rt_kafka_service is not None and rt_kafka_service._consumer is not None:
            rt_kafka_service._consumer.close()
        if rt_kafka_service is not None and rt_kafka_service._producer is not None:
            rt_kafka_service._producer.close()


app = FastAPI(
    title="RT ML Inference Service V2",
    lifespan=rt_lifespan,
)


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    model_loaded = rt_mlflow_loader is not None and rt_mlflow_loader.get_model() is not None
    return JSONResponse(
        content={
            "status": "healthy" if model_loaded else "degraded",
            "model_loaded": model_loaded,
            "service": "rt-ml-infer-v2",
        }
    )

if __name__ == "__main__":
    uvicorn.run(
        "rt_app.main:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
    )