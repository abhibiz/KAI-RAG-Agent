from dotenv import load_dotenv

from backend.config import load_settings
from backend.workers.tasks import ingest_file_job


def run_worker():
    load_dotenv()
    settings = load_settings()
    from redis import Redis
    from rq import Queue, Worker

    redis_conn = Redis.from_url(settings.redis_url)
    queue = Queue("ingest", connection=redis_conn)
    worker = Worker([queue], connection=redis_conn)
    worker.work()


if __name__ == "__main__":
    run_worker()

