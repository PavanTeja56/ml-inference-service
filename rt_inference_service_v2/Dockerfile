FROM python:3.9-slim-buster as rt_builder
WORKDIR /rt_app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.9-slim-buster
WORKDIR /rt_app
COPY --from=rt_builder /usr/local/lib/python3.9/site-packages /usr/local/lib/python3.9/site-packages
COPY --from=rt_builder /usr/local/bin /usr/local/bin
COPY rt_app/ ./rt_app

CMD ["python", "-m", "rt_app.main"]
